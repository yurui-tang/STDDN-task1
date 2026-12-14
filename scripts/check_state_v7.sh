#!/usr/bin/env bash
# Run from the restored STDDN root with the project Python environment active.
set -euo pipefail
out=${1:?Provide a V7 output directory}
phase=${2:?cal, eval, repeat or whole}
mkdir -p "$out"
case "$phase" in
    cal) mode=cal; offset=0;;
    eval) mode=eval; offset=0;;
    repeat) mode=eval; offset=5;;
    whole) mode=whole; offset=2;;
    *) exit 2;;
esac
for d in gc ucy eth hotel; do
    prefix=$out/${d}_$phase
    if [[ -e "$prefix.json" ]]; then echo "Refusing to overwrite $prefix.json"; exit 1; fi
    opts=()
    if [[ $mode != cal ]]; then opts=(--calibration "$out/${d}_cal.json"); fi
    python -u benchmark_state_v7.py --dataset "$d" --phase "$mode" --rounds 3 --warmup 1 --offset "$offset" "${opts[@]}" --output "$prefix.json" > "$prefix.log" 2>&1 || { tail -c 1800 "$prefix.log"; exit 1; }
    grep -aE '^SELECT|^SAVED' "$prefix.log"
done
