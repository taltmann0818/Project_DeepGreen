#!/bin/bash
set -euo pipefail
rev=dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b
dst=reports/kit-h3
src=$dst/controls/src
mkdir -p "$src"
cp Research/kit_infer/Cargo.* "$dst/controls/"
cp Research/kit_infer/src/main.rs "$src/"
pinned_file() { git -C "$HOME/RustRoverProjects/DeepGreenAlgo" show "$rev:src/$1.rs"; }
for f in kronos chronos safetensors; do pinned_file models/$f > "$src/$f.rs"; done
pinned_file research/calendar > "$src/calendar.rs"
pinned_file research/engine | sed -n '2p;6p;18,23p' > "$src/engine.rs"
pinned_file research/alpha | sed -n '/^pub fn rank_map_signed(/,/^}/p; /^pub fn compute_market_beta(/,/^}/p' > "$dst/alpha.rs"
APP_ALPHA_FUNCTIONS="$PWD/$dst/alpha.rs" rustc --edition=2021 -O Research/tempus_h3_stock.rs -o "$dst/stock"
cargo build --locked --offline --release --manifest-path "$dst/controls/Cargo.toml"
