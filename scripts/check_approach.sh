#!/usr/bin/env bash
set -euo pipefail
out=${1:?New directory required}
mkdir "$out"
for d in gc hotel ucy eth; do
    python -u benchmark_clock_v6.py --dataset "$d" --output "$out/${d}_approach.json" --warmup 1 --rounds 2 --methods fixed budget approach approach_half approach_double >"$out/$d.log" 2>&1 || { tail -c 1400 "$out/$d.log"; exit 1; }
    grep -a '^RESULT 0 ' "$out/$d.log"
done
for d in gc hotel ucy eth; do
    python -u benchmark_clock_v6.py --dataset "$d" --output "$out/${d}_distance.json" --warmup 0 --rounds 1 --methods full fixed budget approach approach_half approach_double deadline >"$out/${d}_distance.log" 2>&1 || { tail -c 1400 "$out/${d}_distance.log"; exit 1; }
done
