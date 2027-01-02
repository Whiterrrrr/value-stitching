#!/usr/bin/env bash
# Usage: bash scripts/train_all.sh [--dry-run] [SEED ...]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
opts=()
if [[ ${1:-} == --dry-run ]]; then
    opts+=(--dry-run)
    shift
fi
if [[ $# == 0 ]]; then
    set -- 0
fi
for seed in "$@"; do
    [[ $seed =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; exit 2; }
done

domains=(
    scene-play cube-single-play cube-double-play puzzle-4x4-play
    antmaze-large-navigate antmaze-giant-navigate
    cube-triple-play cube-quadruple-play puzzle-4x5-play puzzle-4x6-play
)
for seed in "$@"; do
    for domain in "${domains[@]}"; do
        for task in {1..5}; do
            bash scripts/train.sh "${opts[@]}" "$domain" "$task" "$seed"
        done
    done
done
