#!/usr/bin/env bash
set -euo pipefail
out=${1:?New directory required}
mkdir "$out"
for d in gc hotel ucy eth; do
    case $d in gc|ucy) p=24;; hotel) p=64;; eth) p=16;; esac
    clocks=()
    for ((i=0;i<p;i++)); do clocks+=("phase$i"); done
    python -u benchmark_clock_v6.py --dataset "$d" --output "$out/${d}_phases.json" --warmup 0 --rounds 1 --methods "${clocks[@]}" >"$out/$d.log" 2>&1 || { tail -c 1400 "$out/$d.log"; exit 1; }
    grep -a '^RESULT' "$out/$d.log" | tail -1
done
