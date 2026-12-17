#!/usr/bin/env bash
set -euo pipefail
out=$(realpath -m "$1")
zara=$(realpath "$2")
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{main,extra,zara,exact,entry,ablate}
run(){
  local phase=$1 d=$2 rep=$3 rounds=$4
  shift 4
  local log="$out/${phase}_${d}_${rep}.log"
  python -u study_v15.py "$d" "$out/$phase" --rep "$rep" --rounds "$rounds" "$@" > "$log" 2>&1 || { tail -18 "$log"; return 1; }
  grep DRIFT_MM "$log"
}
main=(live retain_12 free_12 guard_12 fused_12 guard_8 fused_8 guard_24 fused_24)
for rep in 0 1 2 3 4; do
  trace=(); if [[ $rep == 0 ]]; then trace=(--trace); fi
  for d in gc eth hotel ucy; do
    run main "$d" "$rep" 2 --methods "${main[@]}" "${trace[@]}"
  done
done
more=("${main[@]}" self_12 one_12 phys_12 half_12 twice_12)
run extra gc 0 0 --trace --clips 2040 760 1000 1100 1280 1560 1880 1976 2284 --methods "${more[@]}"
run extra hotel 0 0 --trace --clips 5418 --methods "${more[@]}"
run zara eth 0 0 --trace --zara "$zara" --clips 10020 10200 20020 20200 10100 10280 20100 20280 --methods "${more[@]}"
for d in gc eth hotel ucy; do
  run ablate "$d" 0 0 --trace --methods "${more[@]}"
  run entry "$d" 0 0 --trace --injection entry --methods "${main[@]}"
  run exact "$d" 0 0 --trace --exact --methods live retain_12 free_12 guard_12 fused_12
done
run exact gc 1 0 --trace --exact --clips 2040 --methods live retain_12 free_12 guard_12 fused_12
