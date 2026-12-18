#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")/../src/transfer" && pwd)
base=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
export PYTHONPATH="$base:$code:${PYTHONPATH:-}"
cd "$base"
for seed in 911 912 913 914 915; do
  for ds in gc ucy; do
    dst="$out/h8_${ds}_${seed}"
    if [[ -s "$dst.json" && -s "$dst.npz" ]]; then continue; fi
    python -u "$code/spdiff_v16.py" "$ds" "$seed" "$dst.json" --temporal > "$dst.log" 2>&1 || { tail -c 1900 "$dst.log"; exit 1; }
    echo "$dst done"
  done
done
