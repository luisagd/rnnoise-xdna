use std::cell::RefCell;
use std::fs::File;
use std::path::{Path, PathBuf};
use taconite::direct::{Buffer, Kernel, Session};
use taconite::f32_to_bf16;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// All eight projections use the same kernel. Only the first row is live.
const M: usize = 32;
const K: usize = 384;
const N: usize = 1280;

struct Npu {
    kernel: Kernel,
    input: Buffer,
    output: Buffer,
    weights: Vec<Buffer>,
    session: Session,
    _lock: File,
}

impl Npu {
    fn open() -> Result<Self> {
        // Concurrent sessions can miss the 10 ms audio deadline.
        let dir =
            PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR").ok_or("XDG_RUNTIME_DIR is unset")?);
        let lock = File::options()
            .create(true)
            .append(true)
            .open(dir.join("rnnoise-xdna.lock"))?;
        lock.try_lock()
            .map_err(|_| "rnnoise-xdna is already using the NPU")?;

        let session = Session::open(0)?;
        let kernel = session.load_kernel(
            Path::new("kernels/32x384x1280.xclbin"),
            Path::new("kernels/32x384x1280.bin"),
            None,
            (2 * M * K * N) as u64,
        )?;
        let mut input = session.alloc_of::<u16>(M * K)?;
        input.as_mut_slice::<u16>().fill(0);
        Ok(Self {
            kernel,
            input,
            output: session.alloc_of::<f32>(M * N)?,
            weights: Vec::new(),
            session,
            _lock: lock,
        })
    }

    fn add_weights(&mut self, weights: &[f32], cols: usize) -> Result<()> {
        let mut buffer = self.session.alloc_of::<u16>(K * N)?;
        let padded = buffer.as_mut_slice::<u16>();
        padded.fill(0);
        for (src, dst) in weights
            .chunks_exact(cols)
            .zip(padded.as_chunks_mut::<N>().0)
        {
            pack(src, dst);
        }
        buffer.sync_to_device()?;
        self.weights.push(buffer);
        Ok(())
    }

    fn project(&mut self, layer: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        let weights = self.weights.get(layer).ok_or("unknown RNNoise layer")?;
        let row = &mut self.input.as_mut_slice::<u16>()[..K];
        pack(x, row);
        row[x.len()..].fill(0);
        self.input.sync_to_device()?;
        self.kernel.run(&[&self.input, weights, &self.output])?;
        self.output.sync_from_device()?;
        y.copy_from_slice(&self.output.as_slice::<f32>()[..y.len()]);
        Ok(())
    }
}

fn pack(src: &[f32], dst: &mut [u16]) {
    for (&value, slot) in src.iter().zip(dst) {
        *slot = f32_to_bf16(value);
    }
}

thread_local! {
    static NPU: RefCell<Option<Npu>> = const { RefCell::new(None) };
}

#[unsafe(no_mangle)]
extern "C" fn npu_reset() {
    NPU.with(|cell| *cell.borrow_mut() = None);
}

// The C bridge registers layers in order on the PipeWire main loop.
fn with_npu(run: impl FnOnce(&mut Npu) -> Result<()>) -> bool {
    let result = NPU.with(|cell| -> Result<()> {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(Npu::open()?);
        }
        run(slot.as_mut().unwrap())
    });
    if let Err(error) = result {
        eprintln!("rnnoise-xdna: {error}");
        return false;
    }
    true
}

#[unsafe(no_mangle)]
unsafe extern "C" fn npu_add_weights(rows: usize, cols: usize, weights: *const f32) -> bool {
    if rows == 0 || rows > K || cols == 0 || cols > N || weights.is_null() {
        return false;
    }
    // SAFETY: bridge.c unpacks each layer into a rows × cols float matrix.
    let matrix = unsafe { std::slice::from_raw_parts(weights, rows * cols) };
    with_npu(|npu| npu.add_weights(matrix, cols))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn npu_project(
    layer: usize,
    x: *const f32,
    nx: usize,
    y: *mut f32,
    ny: usize,
) -> bool {
    if nx > K || ny > N || x.is_null() || y.is_null() {
        return false;
    }
    // SAFETY: RNNoise provides disjoint vectors of nx and ny floats.
    let input = unsafe { std::slice::from_raw_parts(x, nx) };
    let output = unsafe { std::slice::from_raw_parts_mut(y, ny) };
    with_npu(|npu| npu.project(layer, input, output))
}
