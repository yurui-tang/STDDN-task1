#!/usr/bin/env bash
# Compare equal graph counts and a range of fixed clocks with measured wall times.
set -euo pipefail
out=${1:?Pass a new directory}
mkdir "$out"
for d in gc ucy eth hotel; do
    p=$out/${d}_tradeoff
    python -u benchmark_clock_v6.py --dataset "$d" --output "$p.json" --methods full fixed graph8 fixed_three_quarters graph4 fixed_half graph1 fixed_quarter fixed_eighth --warmup 1 --rounds 3 > "$p.log" 2>&1 || { tail -c 1600 "$p.log"; exit 1; }
    grep -a '^RESULT 0' "$p.log"
done
