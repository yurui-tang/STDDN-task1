#!/usr/bin/env bash
set -euo pipefail
out=$(realpath -m "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{swap,eight}
for d in gc eth hotel ucy; do
    python -u swap_v14.py "$d" "$out/swap" > "$out/swap/$d.log" 2>&1 || { tail -25 "$out/swap/$d.log"; exit 1; }
    grep SWAP "$out/swap/$d.log"
    python -u study_v14.py "$d" "$out/eight" --rounds 0 --methods live retain_8 quad_8 freefirst_8 freecurv_8 free_8 > "$out/eight/$d.log" 2>&1 || { tail -25 "$out/eight/$d.log"; exit 1; }
    grep DRIFT_MM "$out/eight/$d.log"
done
