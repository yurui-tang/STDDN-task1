#!/usr/bin/env bash
set -euo pipefail
folder=$(realpath -m "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$folder"
for rep in 0 1 2; do
  for d in gc eth ucy hotel; do
    python -u benchmark_topology.py "$d" "$folder" --rep "$rep" --rounds 2 \
      --methods live old response_12 degree_12 linear_12 radial_12 retain_12 retain_16 retain_24 \
      >"$folder/${d}_$rep.log" 2>&1 || { tail -24 "$folder/${d}_$rep.log"; exit 1; }
    echo "done $d $rep"
  done
done
