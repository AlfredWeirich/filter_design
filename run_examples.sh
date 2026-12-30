#!/usr/bin/env bash
set -euo pipefail

run_pkg_examples() {
    local pkg="$1"
    local dir="$2"
    shift 2
    for file in "$dir"/examples/*.rs; do
        local name
        name="$(basename "$file" .rs)"
        if [[ $# -gt 0 ]]; then
            cargo run -p "$pkg" --example "$name" -- "$@"
        else
            cargo run -p "$pkg" --example "$name"
        fi
    done
}

run_pkg_examples filter-design crates/filter-design "$@"
run_pkg_examples filter-design-lsp crates/filter-design-lsp "$@"
