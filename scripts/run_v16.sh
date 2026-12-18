#!/usr/bin/env bash
set -euo pipefail
# Inputs are the archived prepared trees, with original model weights and data.
code=$(cd "$(dirname "$0")/../src/transfer" && pwd)
base=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
export PYTHONPATH="$base:$code:${PYTHONPATH:-}"
cd "$base"
run() {
  local tag=$1 path=$2
  shift 2
  if [[ -s "$out/$tag.json" && -s "$out/$tag.npz" ]]; then return; fi
  python -u "$code/$path" "$@" "$out/$tag.json" > "$out/$tag.log" 2>&1 || { tail -c 1700 "$out/$tag.log"; exit 1; }
  echo "$tag done"
}
for seed in 901 902 903 904 905; do
  if [[ -f gc_multi300.pt ]]; then
    for dataset in gc ucy; do run "sp_${dataset}_$seed" spdiff_v16.py "$dataset" "$seed"; done
  elif [[ -f checkpoint/demonstration/model_final.bin ]]; then
    run "tec_$seed" tec_v16.py "$seed"
  else
    echo 'No matching frozen weights in the selected tree' >&2; exit 1
  fi
done
