#!/usr/bin/env bash
# Run from src/stddn or the equivalent restored project root. Outputs go to a new directory.
set -euo pipefail
out=${1:-results/depth_$(date +%Y%m%d_%H%M%S)}
if [[ -e "$out" ]]; then echo "Choose a new output directory" >&2; exit 2; fi
mkdir -p "$out"
run() {
    local d=$1 name=$2 offset=$3
    shift 3
    python -u benchmark_depth_v5.py --dataset "$d" --output "$out/${d}_${name}.json" \
        --warmup 1 --rounds 2 --offset "$offset" "$@" >"$out/${d}_${name}.log" 2>&1 || {
            tail -c 1600 "$out/${d}_${name}.log" >&2
            exit 1
        }
    grep -a 'RESULT [01] fast ' "$out/${d}_${name}.log"
}
scenes=(gc ucy eth hotel gc gc gc gc gc)
for i in "${!scenes[@]}"; do
    extra=()
    if [[ $i == 8 ]]; then extra=(--check-interval 6); fi
    run "${scenes[i]}" "expiry$i" "$i" --methods risk graph trim expiry fast fixed "${extra[@]}"
done
for i in 1 2 3 4; do
    for d in ucy eth hotel; do run "$d" "confirm$i" "$i" --methods risk fast; done
done
