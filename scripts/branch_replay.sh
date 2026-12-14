#!/usr/bin/env bash
set -euo pipefail
out=${1:?New directory required}
mkdir "$out"
for d in gc hotel ucy; do
    python -u intervene_v6.py --dataset "$d" --output "$out/${d}_trials.json" > "$out/$d.log" 2>&1 || { tail -c 1600 "$out/$d.log"; exit 1; }
    grep -a '^TRIAL' "$out/$d.log" | tail -1
done
