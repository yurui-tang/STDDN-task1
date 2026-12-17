#!/usr/bin/env bash
# Follow-up after identifying error on GC and HOTEL in the first V15 replication.
set -euo pipefail
out=$(realpath -m "$1"); root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{wall,wall_extra,direct}
run(){
  local phase=$1 d=$2 rep=$3 rounds=$4; shift 4
  local log="$out/${phase}_${d}_${rep}.log"
  python -u both_v15.py "$d" "$out/$phase" --rep "$rep" --rounds "$rounds" "$@" > "$log" 2>&1 || { tail -18 "$log"; return 1; }
  grep DRIFT_MM "$log"
}
wall=(live retain_12 free_12 guard_12 fused_12 wall_12 dual_12 both_12 dual_8 both_8)
for rep in 0 1 2 3 4; do
  trace=(); if [[ $rep == 0 ]]; then trace=(--trace); fi
  for d in gc hotel; do run wall "$d" "$rep" 2 "${trace[@]}" --methods "${wall[@]}"; done
  for d in gc eth hotel ucy; do run direct "$d" "$rep" 2 --exact "${trace[@]}" --methods live free_12 dual_12 both_12; done
done
run wall_extra gc 0 0 --trace --clips 2040 760 1000 1100 1280 1560 1880 1976 2284 --methods "${wall[@]}"
run wall_extra hotel 0 0 --trace --clips 5418 --methods "${wall[@]}"
