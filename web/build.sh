#!/usr/bin/env bash
# Build the wasm module into web/pkg. Requires the wasm32-unknown-unknown target
# and wasm-bindgen-cli matching the wasm-bindgen version in Cargo.lock.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build -p vanity-web --target wasm32-unknown-unknown --release
wasm-bindgen --target web --no-typescript --out-dir web/pkg \
  target/wasm32-unknown-unknown/release/vanity_web.wasm
echo "built web/pkg. Serve the web/ directory, e.g.: python3 -m http.server -d web 8080"
