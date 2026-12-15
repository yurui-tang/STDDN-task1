#!/usr/bin/env bash
set -euo pipefail
out=$(realpath -m "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{fit,fitfast}
for d in gc eth hotel ucy; do
  for label in fit fitfast; do
    opts=()
    if [[ $label == fit ]]; then opts=(--exact); fi
    f="$out/$label/${d}_0_0.json"
    if [[ ! -f "$f" ]]; then
      python -u study_v14.py "$d" "$out/$label" --rounds 0 "${opts[@]}" --methods live retain_12 free_12 linearfit_12 meanfit_12 fit_12 hybrid_12 > "$f.log" 2>&1 || { tail -25 "$f.log"; exit 1; }
      grep DRIFT_MM "$f.log"
    fi
  done
done
