#!/usr/bin/env bash
set -euo pipefail
out=$(realpath -m "$1")
zara=$(realpath "$2")
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{main,entry,extra,zara,unseen,space}
run() {
  local phase=$1 d=$2 rep=$3
  shift 3
  local log="$out/${phase}_${d}_$rep.log"
  python -u study_v14.py "$d" "$out/$phase" --rep "$rep" "$@" > "$log" 2>&1 || { tail -32 "$log"; return 1; }
  grep DRIFT_MM "$log"
}
for rep in 0 1 2 3 4; do
  for d in gc eth hotel ucy; do
    run main "$d" "$rep" --methods live features_4 response_12 retain_12 quad_12 retain_24 quad_24
  done
done
for d in gc eth hotel ucy; do
  run entry "$d" 0 --injection entry --rounds 1 --methods live features_4 retain_12 quad_12 retain_24 quad_24
  run space "$d" 0 --exact --rounds 1 --methods live retain_12 quad_12 retain_24 quad_24 retain_48 quad_48
 done
run extra gc 0 --rounds 1 --clips 760 1000 1100 1280 1560 1880 1976 2040 2284 --methods live retain_12 quad_12 retain_24 quad_24
run extra hotel 0 --rounds 1 --clips 5418 --methods live retain_12 quad_12 retain_24 quad_24
run zara eth 0 --rounds 1 --zara "$zara" --clips 10020 10200 20020 20200 --methods live retain_12 quad_12 retain_24 quad_24
run unseen eth 0 --rounds 1 --zara "$zara" --clips 10100 10280 20100 20280 --methods live retain_12 quad_12 retain_24 quad_24
