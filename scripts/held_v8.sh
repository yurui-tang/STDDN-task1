#!/usr/bin/env bash
set -euo pipefail
mkdir -p held
for rep in 0 1 2; do
  for dataset in gc hotel; do
    clips=(760 1100 1280 1880 1976 2040 2284)
    if [[ $dataset == hotel ]]; then clips=(5418); fi
    pending=()
    for clip in "${clips[@]}"; do
      if [[ ! -s held/${dataset}_${clip}_830_${rep}.json ]]; then pending+=("$clip"); fi
    done
    if (( ${#pending[@]} )); then
      python -u benchmark_v8.py "$dataset" held --clips "${pending[@]}" --rep "$rep" --rounds 2 --methods full fixed half dual4 dual8 center plain delta delta_half > "held/${dataset}_${rep}.log" 2>&1 || { tail -n 15 "held/${dataset}_${rep}.log"; exit 1; }
      tail -n 1 "held/${dataset}_${rep}.log"
    fi
  done
done
