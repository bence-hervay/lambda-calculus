#!/usr/bin/env bash
# Runs every check a change must pass before it is committed:
# formatting, lints (warnings are errors) and the whole test suite.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features --quiet -- -D warnings
cargo test --workspace --all-features --quiet
