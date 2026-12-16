# rnnoise-xdna

A 48 kHz mono PipeWire microphone that suppresses background noise with
[RNNoise](https://github.com/xiph/rnnoise). The AMD XDNA 2 NPU runs the
convolution and GRU matrix products. The CPU handles the rest.

## Install

You need Linux with `amdxdna`, access to `/dev/accel/accel0`, PipeWire,
WirePlumber and systemd. Build with GCC, GNU make, pkg-config, PipeWire
headers, Rust 1.89+, curl and uv.

```sh
make -j2
make install   # installs under ~/.local
```

On Arch, use `(cd packaging && makepkg -si)` instead for a system-wide install.

## Use

Run `pactl list short sources` and copy your microphone's name into
`~/.config/rnnoise-xdna.conf`. Replace the example below with your own input.

```ini
MIC_INPUT=alsa_input.pci-0000_00_1f.3.analog-stereo
```

```sh
systemctl --user daemon-reload
systemctl --user enable --now rnnoise-xdna.service
```

Set **RNNoise (XDNA)** as your default input so apps keep using it after
you reconnect the microphone. If the NPU fails, audio passes through unfiltered.
Check `journalctl --user -u rnnoise-xdna -n 5` for the current mode.

To bypass RNNoise, create `~/.local/state/rnnoise-xdna/disabled` and run
`systemctl --user reload rnnoise-xdna`. Remove the file and reload to resume.

## Benchmark

Mean time per 10 ms frame on a Ryzen AI 7 350. Run `make check` with the
service stopped to compare the same synthetic signal on both paths.

| Processing | Elapsed | CPU time | Missed deadlines |
|---|---:|---:|---:|
| CPU | 0.385 ms | 0.379 ms | 0 / 1,450 |
| CPU + XDNA 2 | 1.049 ms | 0.117 ms | 0 / 1,450 |

Five runs of 300 frames each, excluding the first 10 frames per run.
These timings cover RNNoise processing only. PipeWire buffering adds latency.
