// Single-threaded inference. Sessions own each padded projection until reset.
use std::cell::RefCell;
use std::fs::File;
use std::path::{Path, PathBuf};
use taconite::direct::{Buffer, Kernel, Session};
use taconite::f32_to_bf16;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
struct Projection {
    kernel: Kernel,
    a: Buffer,
    b: Buffer,
    c: Buffer,
    rows: usize,
    inner: usize,
    cols: usize,
    k: usize,
    n: usize,
}

impl Projection {
    fn create(session: &Session, shape: [usize; 3], padded: [usize; 3], w: &[f32]) -> Result<Self> {
        let [rows, inner, cols] = shape;
        let [m, k, n] = padded;
        let base = format!("kernels/{m}x{k}x{n}");
        let kernel = session.load_kernel(
            Path::new(&format!("{base}.xclbin")),
            Path::new(&format!("{base}.bin")),
            None,
            (2 * m * k * n) as u64,
        )?;
        let mut a = session.alloc_of::<u16>(m * k)?;
        let mut b = session.alloc_of::<u16>(k * n)?;
        let c = session.alloc_of::<f32>(m * n)?;
        a.as_mut_slice::<u16>().fill(0);
        let packed = b.as_mut_slice::<u16>();
        packed.fill(0);
        for (src, dst) in w.chunks_exact(cols).zip(packed.chunks_exact_mut(n)) {
            for (x, y) in src.iter().zip(dst) {
                *y = f32_to_bf16(*x);
            }
        }
        b.sync_to_device()?;
        Ok(Self {
            kernel,
            a,
            b,
            c,
            rows,
            inner,
            cols,
            k,
            n,
        })
    }
    fn apply(&mut self, x: &[f32], y: &mut [f32]) -> Result<f64> {
        if x.len() != self.rows * self.inner || y.len() != self.rows * self.cols {
            return Err("projection shape mismatch".into());
        }
        let a = self.a.as_mut_slice::<u16>();
        for (src, dst) in x.chunks_exact(self.inner).zip(a.chunks_exact_mut(self.k)) {
            for (v, p) in src.iter().zip(dst) {
                *p = f32_to_bf16(*v);
            }
        }
        self.a.sync_to_device()?;
        let elapsed = self.kernel.run(&[&self.a, &self.b, &self.c])?;
        self.c.sync_from_device()?;
        for (src, dst) in self
            .c
            .as_slice::<f32>()
            .chunks_exact(self.n)
            .zip(y.chunks_exact_mut(self.cols))
        {
            dst.copy_from_slice(&src[..self.cols]);
        }
        Ok(elapsed.as_secs_f64() * 1000.)
    }
}
// Two simultaneous inference sessions can miss the 10 ms audio deadline.
struct Bank {
    layers: Vec<Projection>,
    session: Session,
    _lock: File,
}

impl Bank {
    fn open() -> Result<Self> {
        let dir =
            PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR").ok_or("XDG_RUNTIME_DIR is unset")?);
        let lock = File::options()
            .create(true)
            .append(true)
            .open(dir.join("rnnoise-xdna.lock"))?;
        lock.try_lock()
            .map_err(|_| "rnnoise-xdna is already using the NPU")?;
        Ok(Self {
            layers: Vec::new(),
            session: Session::open(0)?,
            _lock: lock,
        })
    }
}

thread_local! {
    static BANK: RefCell<Option<Bank>> = const { RefCell::new(None) };
}
#[unsafe(no_mangle)]
pub extern "C" fn reset_bank() {
    BANK.with(|b| *b.borrow_mut() = None);
}

// SAFETY: The C bridge passes a contiguous float32 array of inner * cols values.
#[unsafe(no_mangle)]
unsafe extern "C" fn register_projection(
    rows: usize,
    inner: usize,
    cols: usize,
    m: usize,
    k: usize,
    n: usize,
    w: *const f32,
) -> i32 {
    if rows == 0
        || inner == 0
        || cols == 0
        || rows > m
        || inner > k
        || cols > n
        || m > 256
        || k > 1024
        || n > 2048
        || w.is_null()
    {
        return -1;
    }
    let weights = unsafe { std::slice::from_raw_parts(w, inner * cols) };
    let r = BANK.with(|b| -> Result<i32> {
        let mut bank = b.borrow_mut();
        if bank.is_none() {
            *bank = Some(Bank::open()?);
        }
        let bank = bank.as_mut().unwrap();
        let p = Projection::create(&bank.session, [rows, inner, cols], [m, k, n], weights)?;
        bank.layers.push(p);
        Ok((bank.layers.len() - 1) as i32)
    });
    r.unwrap_or_else(|e| {
        eprintln!("{e}");
        -1
    })
}

// SAFETY: the caller owns two disjoint buffers of the declared sizes.
#[unsafe(no_mangle)]
unsafe extern "C" fn project(id: usize, x: *const f32, nx: usize, y: *mut f32, ny: usize) -> f64 {
    if x.is_null() || y.is_null() {
        return -1.;
    }
    let r = BANK.with(|b| -> Result<f64> {
        let mut bank = b.borrow_mut();
        let bank = bank.as_mut().ok_or("no active bank")?;
        let p = bank.layers.get_mut(id).ok_or("unknown projection")?;
        p.apply(unsafe { std::slice::from_raw_parts(x, nx) }, unsafe {
            std::slice::from_raw_parts_mut(y, ny)
        })
    });
    r.unwrap_or_else(|e| {
        eprintln!("{e}");
        -1.
    })
}
