#!/usr/bin/env bash
# Deterministic regressions only. No speed claims from warmup.
set -euo pipefail
out=$(realpath -m "$1")
zara=$(realpath "$2")
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{free_extra,free_zara,free_entry}
run(){
    local phase=$1 d=$2
    shift 2
    local log="$out/${phase}_${d}.log"
    python -u study_v14.py "$d" "$out/$phase" --rounds 0 --methods live retain_12 freefirst_12 free_12 free_8 "$@" > "$log" 2>&1 || { tail -22 "$log"; return 1; }
    grep DRIFT_MM "$log"
}
run free_extra gc --clips 2040 760 1000 1100 1280 1560 1880 1976 2284
run free_extra hotel --clips 5418
run free_zara eth --zara "$zara" --clips 10020 10200 20020 20200 10100 10280 20100 20280
for d in gc eth hotel ucy; do run free_entry "$d" --injection entry; done
