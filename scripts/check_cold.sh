#!/usr/bin/env bash
set -euo pipefail
mkdir -p cold
for d in gc ucy eth hotel; do
  echo "$d"
  python -u benchmark_topology.py "$d" cold --injection entry --methods live features joint cold direct oracleh features_4 --rounds 2 > "cold/${d}.log" 2>&1 || { tail -15 "cold/${d}.log"; exit 1; }
done
