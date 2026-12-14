#!/usr/bin/env bash
set -euo pipefail
mkdir -p tangent
for i in 0 1 2; do
  for d in gc ucy eth hotel; do
    echo "response $d $i"
    python -u benchmark_topology.py "$d" tangent --rep "$i" --rounds 2 --methods live features joint zero response response_8 response_12 response_24 features_4 features_8 > "tangent/${d}_${i}.log" 2>&1 || { tail -20 "tangent/${d}_${i}.log"; exit 1; }
  done
done
