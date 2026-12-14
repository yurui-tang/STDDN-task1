#!/usr/bin/env bash
# Exploratory evaluation after examining the four original clips. Lock the period at 12.
set -euo pipefail
mkdir -p fixed12
for i in 0 1 2; do
  for d in gc hotel; do
    clips=(1000 1560 760 1100 1280 1880 1976 2040 2284)
    if [[ $d == hotel ]]; then clips=(5418); fi
    echo "$d $i"
    python -u benchmark_topology.py "$d" fixed12 --clips "${clips[@]}" --rep "$i" --rounds 2 --methods live features_4 response_12 features_12 > "fixed12/${d}_${i}.log" 2>&1 || { tail -18 "fixed12/${d}_${i}.log"; exit 1; }
  done
done
