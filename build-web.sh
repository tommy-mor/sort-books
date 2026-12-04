#!/bin/sh
# Build the wasm visualizer into web/pkg. Uses the rustup toolchain: the
# Homebrew rustc has no wasm32-unknown-unknown target.
set -e
cd "$(dirname "$0")"
if command -v rustup >/dev/null; then
  PATH="$(dirname "$(rustup which rustc)"):$PATH"
fi
wasm-pack build crates/viz --release --target web --out-dir ../../web/pkg --no-typescript
