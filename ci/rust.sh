#!/usr/bin/env bash
# Run only in a clean, disposable checkout. Never replace a developer's lock.
set -euo pipefail
uname -srm
rustup toolchain install "${RUSTUP_TOOLCHAIN:?}" --profile minimal --component clippy
rustc -Vv
cargo --version
cargo clippy --version
test ! -e Cargo.lock
test ! -L Cargo.lock
cp ci/Cargo.lock Cargo.lock
