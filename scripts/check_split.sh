#!/usr/bin/env bash
set -euo pipefail
out=${1:?Pass a new directory}
mkdir "$out"
for d in gc ucy eth hotel; do
    p=$out/${d}_split
    python -u benchmark_clock_v6.py --dataset "$d" --output "$p.json" --methods full fixed graph1 graph4 graph8 budget budget_graph1 --warmup 0 --rounds 1 > "$p.log" 2>&1 || { tail -c 1300 "$p.log"; exit 1; }
    grep -a '^RESULT 0' "$p.log"
done
