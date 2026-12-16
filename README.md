# rnnoise-xdna

A 48 kHz mono PipeWire microphone for AMD XDNA 2. Eight RNNoise projections
run on the NPU. The CPU handles the rest. Tested on a Ryzen AI 7 350 with
the Linux amdxdna driver.

## Build

Requires GCC, make, pkg-config, PipeWire headers, Rust 1.89+, curl and uv.
The first build downloads RNNoise, its weights and the AIE toolchain.

```sh
make -j2
make check    # CPU vs NPU on synthetic audio, with the service stopped
make install  # under ~/.local
```

On Arch, `(cd packaging && makepkg -si)` installs system-wide instead.

## Use

Choose a source name from `pactl list short sources`. Set it in
`~/.config/rnnoise-xdna.conf`, for example:

```ini
MIC_INPUT=alsa_input.pci-0000_00_1f.3.analog-stereo
```

```sh
systemctl --user daemon-reload
systemctl --user enable --now rnnoise-xdna.service
```

Select **RNNoise (XDNA)** in your audio settings. The service waits for
the configured input and passes audio through if NPU initialization fails.
Check `journalctl --user -u rnnoise-xdna` for the current mode.

To bypass the filter, create `~/.local/state/rnnoise-xdna/disabled` and run
`systemctl --user reload rnnoise-xdna`. Remove the file and reload to resume.
