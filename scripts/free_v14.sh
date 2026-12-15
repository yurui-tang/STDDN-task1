#!/usr/bin/env bash
set -euo pipefail
out=$(realpath -m "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{free,isolated,secant}
bench(){
  local tag=$1 d=$2 rep=$3
  shift 3
  local path="$out/$tag/${d}_0_$rep.json"
  if [[ ! -f "$path" ]]; then
    python -u study_v14.py "$d" "$out/$tag" --rep "$rep" "$@" > "$path.log" 2>&1 || { tail -30 "$path.log"; return 1; }
    grep DRIFT_MM "$path.log"
  fi
}
for d in gc eth hotel ucy; do
  bench free "$d" 0 --methods live retain_12 quad_12 freefirst_12 free_12 free_8 free_24
  bench isolated "$d" 0 --exact --rounds 0 --methods live retain_12 quad_12 freefirst_12 freecurv_12 free_12
  bench secant "$d" 0 --rounds 0 --methods live retain_12 quad_12 secant_12 norm_12
 done
for rep in 1 2 3 4; do
  for d in gc eth hotel ucy; do
    bench free "$d" "$rep" --methods live retain_12 quad_12 freefirst_12 free_12 free_8 free_24
  done
done
