#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if ! command -v jq >/dev/null; then
    printf '%s\n' 'Install jq with your system package manager and run this script again.' >&2
    exit 1
fi

install_root="$PWD/.check-tools"
cargo install --root "$install_root" --locked cargo-depgraph-check --version '=0.1.0'
cargo install --root "$install_root" --locked cargo-fallow --version '=0.7.3'
cargo install --root "$install_root" --locked cargo-nextest --version '=0.9.154' \
    --no-default-features --features default-no-update
