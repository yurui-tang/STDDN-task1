#!/usr/bin/env bash
set -euo pipefail
out=${1:?Pass a new results directory}
mkdir "$out"
run() {
    local scene=$1 job=$2
    shift 2
    local path=$out/${scene}_${job}
    python -u benchmark_clock_v6.py --dataset "$scene" --output "$path.json" "$@" >"$path.log" 2>&1 || { tail -c 1800 "$path.log"; exit 1; }
    grep -aE '^RESULT 0 |^CHECK ' "$path.log" | tail -15
}
for d in gc hotel ucy eth; do
    case $d in gc|ucy) p=24;; hotel) p=64;; eth) p=16;; esac
    run "$d" screen --methods fixed budget balanced deadline capped phase$((p/4)) phase$((p/2)) phase$((3*p/4)) old corrected dense_old dense
    run "$d" legacy --mode entry --methods old fixed balanced --warmup 0 --rounds 1
done
for d in gc hotel ucy eth; do
    run "$d" controls --methods reference old reference_dense dense full baseline --warmup 0 --rounds 1
done
