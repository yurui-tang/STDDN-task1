#!/usr/bin/env bash
# Additional control: on the captured rollout, align all full LSTM calls.
set -euo pipefail
out=$(realpath -m "$1"); root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{matched,logs}
for rep in 0 1 2 3 4; do
  for d in gc hotel ucy eth; do
    if [[ -s $out/matched/${d}_0_${rep}.json ]]; then continue; fi
    log="$out/logs/matched_${d}_${rep}.log"
    trace=(); if ((rep==0)); then trace=(--trace); fi
    echo "START matched $d $rep $(date -u +%T)"
    python -u both_v15.py "$d" "$out/matched" --rep "$rep" --rounds 2 "${trace[@]}" --injection window \
      --methods live features_8 both_8 features_12 both_12 features_4 old > "$log" 2>&1 || { tail -20 "$log"; exit 1; }
    grep DRIFT_MM "$log"
  done
done
echo COMPLETE
