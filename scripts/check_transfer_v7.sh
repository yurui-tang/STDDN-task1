#!/usr/bin/env bash
# Run in the restored independent SPDiff clone, with interval_v7.py beside the sampler.
set -euo pipefail
export PYTHONPATH=$PWD
out=${1:?Specify output directory}
mkdir -p "$out"
for seed in 777 778 779; do
    for d in gc ucy; do
        prefix=$out/${d}_transfer_$seed
        if [[ -e "$prefix.json" ]]; then echo "Refusing to overwrite $prefix.json"; exit 1; fi
        python -u transfer_clock.py --dataset "$d" --seed "$seed" --extended --confirm --weights multi300 --centered --out "$prefix.json" > "$prefix.log" 2>&1 || { tail -c 1800 "$prefix.log"; exit 1; }
        echo "SAVED $prefix.json"
    done
done
