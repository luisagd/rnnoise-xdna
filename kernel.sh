#!/bin/bash
set -euo pipefail
cd build
mkdir -p kernels
uv run --no-project --python 3.12 --with fastflow-sdk==0.1.0 env HOME="$PWD" python whole.py \
    --dev npu2 -M 32 -K 384 -N 1280 -m 8 -k 64 -n 32 --n-aie-cols 8 \
    --dtype_in bf16 --dtype_out f32 \
    --xclbin-path "$PWD/kernels/32x384x1280.xclbin" \
    --insts-path "$PWD/kernels/32x384x1280.bin"
