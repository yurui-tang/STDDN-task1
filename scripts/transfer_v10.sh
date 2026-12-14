#!/usr/bin/env bash
# Run after the SPDiff multi300 training recipe, passing the prepared checkout path.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "${1:?Path to the prepared SPDiff directory}"
cp "$repo"/src/transfer/{spdiff_cache,transfer_clock,train_transport}.py "$repo"/src/stddn/{message_v10,response_v11,transport_v8,interval_v7}.py .
mkdir -p v10 v11
for d in gc ucy; do
  test -f "${d}_t.pt" || python train_transport.py "$d" "${d}_t.pt"
done
for seed in 777 778 779; do
  for d in gc ucy; do
    python -u transfer_clock.py --dataset "$d" --seed "$seed" --weights multi300 --extended --confirm --centered --transport "${d}_t.pt" --messages --out "v10/${d}_${seed}.json"
  done
done
for seed in 777 778 779; do
  for d in gc ucy; do
    python -u transfer_clock.py --dataset "$d" --seed "$seed" --weights multi300 --extended --confirm --centered --transport "${d}_t.pt" --messages --response --out "v11/${d}_${seed}.json"
  done
done
