#!/usr/bin/env bash
# Place four frozen *_cal.json records from V7 in the output directory first.
set -euo pipefail
out=${1:?Pass the directory containing the V7 calibration JSONs}
phase=${2:?eval, repeat or whole}
case "$phase" in
    eval) mode=eval; offset=0;;
    repeat) mode=eval; offset=5;;
    whole) mode=whole; offset=2;;
    *) exit 2;;
esac
for d in gc ucy eth hotel; do
    prefix=$out/${d}_interval_$phase
    if [[ -e "$prefix.json" ]]; then echo "Refusing to overwrite $prefix.json"; exit 1; fi
    python -u benchmark_state_v7.py --dataset "$d" --phase "$mode" --rounds 3 --warmup 1 --offset "$offset" --calibration "$out/${d}_cal.json" --interval --output "$prefix.json" > "$prefix.log" 2>&1 || { tail -c 1800 "$prefix.log"; exit 1; }
    grep -a '^SAVED' "$prefix.log"
done
