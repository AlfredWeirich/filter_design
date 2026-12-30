#!/usr/bin/env bash
set -euo pipefail

for file in examples/*.rs; do
    name="$(basename "$file" .rs)"
    if [[ $# -gt 0 ]]; then
        cargo run --example "$name" -- "$@"
    else
        cargo run --example "$name"
    fi
done
