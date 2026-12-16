#!/bin/bash
# Build an immutable export without changing the production checkout.
set -euo pipefail
revision=dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b
source_repo=${1:?Supply the path to your DeepGreenAlgo clone}
root="$(cd "$(dirname "$0")/.." && pwd)"
dest="$root/artifacts/rust/$revision"
mkdir -p "$dest"
tmp="$(mktemp -d "$dest/src-XXXXXXXX")"
git -C "$source_repo" archive "$revision" | tar -x -C "$tmp"
cmp "$root/Research/wandb_backtest.py" "$tmp/Research/wandb_backtest.py"
cargo build --locked --release --manifest-path "$tmp/Cargo.toml" --target-dir "$dest/target" --jobs 4
cp "$dest/target/release/DeepGreen" "$dest/DeepGreen"
for library in libonnxruntime.dylib libonnxruntime.so; do
    if [[ -f "$source_repo/target/ort-cache/$library" ]]; then
        cp "$source_repo/target/ort-cache/$library" "$dest/$library"
        shasum -a 256 "$dest/$library"
    fi
done
shasum -a 256 "$dest/DeepGreen"
