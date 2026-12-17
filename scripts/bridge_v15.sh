#!/usr/bin/env bash
# Same observation protocol and paired wall time for original risk budget and V15.
set -euo pipefail
out=$(realpath -m "$1"); root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out/bridge"
for rep in 0 1 2 3 4; do
  trace=(); if [[ $rep == 0 ]]; then trace=(--trace); fi
  for d in gc eth hotel ucy; do
    log="$out/bridge_${d}_${rep}.log"
    if [[ ! -f "$out/bridge/${d}_0_${rep}.json" ]]; then
      python -u both_v15.py "$d" "$out/bridge" --rep "$rep" --rounds 2 "${trace[@]}" --methods live old retain_12 free_12 dual_12 both_12 both_8 > "$log" 2>&1 || { tail -15 "$log"; exit 1; }
      grep DRIFT_MM "$log"
    fi
  done
done
