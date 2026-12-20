#!/usr/bin/env bash
set -euo pipefail
out=$(realpath -m "$1"); root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{main,logs,entry}
{ git rev-parse HEAD; nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv; nvcc --version; lscpu | grep 'Model name'; } > "$out/host.txt"
run() {
  local kind=$1 d=$2 rep=$3 proto=$4; shift 4
  local log="$out/logs/${kind}_${d}_${rep}.log"
  if [[ -s $out/$kind/${d}_${rep}.json ]]; then return; fi
  echo "START $kind $d $rep $(date -u +%T)"
  nvidia-smi --query-gpu=temperature.gpu,clocks.gr,power.draw,memory.used --format=csv
  python -u unified_v17.py "$d" "$out/$kind" --rep "$rep" --injection "$proto" "$@" > "$log" 2>&1 || { tail -30 "$log"; exit 1; }
  grep '^RESULT' "$log"
}
scenes=(gc hotel ucy eth)
for rep in 0 1 2 3 4; do
  for i in 0 1 2 3; do run main "${scenes[(i+rep)%4]}" "$rep" window; done
done
for d in "${scenes[@]}"; do run entry "$d" 0 entry --rounds 0; done
echo COMPLETE
