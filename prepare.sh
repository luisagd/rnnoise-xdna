#!/bin/bash
set -euo pipefail
mkdir -p build/rnnoise
cd build
fetch() {
    local file=$1 url=$2 hash
    hash=$(awk -v name="$file" '$2 == name {print $1}' ../SHA256SUMS)
    if printf '%s  %s\n' "$hash" "$file" | sha256sum -c --status 2>/dev/null; then
        return
    fi
    curl -fsSL --retry 2 "$url" -o "$file.part"
    printf '%s  %s.part\n' "$hash" "$file" | sha256sum -c -
    mv "$file.part" "$file"
}

rn=70f1d256acd4b34a572f999a05c87bf00b67730d
aie=08169725b2a82a00137033495de3dc17918f9596
model=$(awk '$2 == "weights.tgz" {print $1}' ../SHA256SUMS)
fetch rn.tar.gz "https://codeload.github.com/xiph/rnnoise/tar.gz/$rn"
fetch weights.tgz "https://media.xiph.org/rnnoise/models/rnnoise_data-$model.tar.gz"
fetch whole.py "https://raw.githubusercontent.com/Xilinx/mlir-aie/$aie/programming_examples/basic/matrix_multiplication/whole_array/whole_array.py"
tar xzf rn.tar.gz --strip-components=1 -C rnnoise
test "$(cat rnnoise/model_version)" = "$model"
tar xzf weights.tgz -C rnnoise
