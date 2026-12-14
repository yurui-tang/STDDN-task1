#!/usr/bin/env bash
# Run from the restored STDDN root, after loading its environment.
set -euo pipefail
out=${1:?Pass a new output directory}
mkdir "$out"
for d in gc ucy eth hotel; do
    p=$out/${d}_joint
    python -u benchmark_training.py --dataset "$d" --output "$p.json" > "$p.log" 2>&1 || { tail -c 1600 "$p.log"; exit 1; }
    grep -aE '^STEP|^DELTA' "$p.log" | tail -5
    p=$out/${d}_sequence
    python -u train_sequence.py --dataset "$d" --output "$p.json" > "$p.log" 2>&1 || { tail -c 1600 "$p.log"; exit 1; }
    tail -c 600 "$p.log"
done
