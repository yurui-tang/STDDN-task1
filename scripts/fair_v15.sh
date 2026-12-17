#!/usr/bin/env bash
# Additional test after the 34-clip analysis. Only the history interval is matched.
set -euo pipefail
out=$(realpath -m "$1"); zara=$(realpath "$2"); extra=$(realpath "$3")
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{fair,fair_extra}
run(){
  local phase=$1 d=$2 rep=$3 rounds=$4 label=$5;shift 5
  local log="$out/${phase}_${d}_${rep}_${label}.log"
  python -u both_v15.py "$d" "$out/$phase" --rep "$rep" --rounds "$rounds" "$@" --methods live retain_8 free_8 dual_8 both_8 retain_12 both_12 > "$log" 2>&1 || { tail -14 "$log"; return 1; }
  grep DRIFT_MM "$log"
}
for rep in 0 1 2 3 4; do
  trace=(); if [[ $rep == 0 ]]; then trace=(--trace); fi
  for d in gc eth hotel ucy; do
    if [[ ! -f "$out/fair/${d}_0_${rep}.json" ]]; then run fair "$d" "$rep" 2 main "${trace[@]}"; fi
  done
done
run fair_extra gc 0 0 gc --trace --clips 2040 760 1000 1100 1280 1560 1880 1976 2284
run fair_extra hotel 0 0 hotel --trace --clips 5418
run fair_extra eth 0 0 zara --trace --zara "$zara" --clips 10020 10200 20020 20200 10100 10280 20100 20280
python -u fair_v15.py "$extra" "$out/fair_extra" > "$out/fair_new.log" 2>&1 || { tail -15 "$out/fair_new.log"; exit 1; }
grep DRIFT_MM "$out/fair_new.log"
