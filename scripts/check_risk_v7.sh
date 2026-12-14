#!/usr/bin/env bash
set -euo pipefail
out=${1:?Provide an output directory}
mkdir -p "$out"
eighths=${2:-12}
case "$eighths" in
    12) label=risk;;
    9) label=mild;;
    *) exit 2;;
esac
for offset in 0 2; do
    for d in gc ucy eth hotel; do
        prefix=$out/${d}_${label}_$offset
        if [[ -e "$prefix.json" ]]; then echo "Refusing to overwrite $prefix.json"; exit 1; fi
        python -u benchmark_risk_v7.py --dataset "$d" --output "$prefix.json" --offset "$offset" --eighths "$eighths" > "$prefix.log" 2>&1 || { tail -c 1800 "$prefix.log"; exit 1; }
        grep -a '^SAVED' "$prefix.log"
    done
done
