#!/usr/bin/env bash
set -euo pipefail
out=$(realpath -m "$1"); root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{audit,scale}
status=0
for d in gc eth hotel ucy; do
  if [[ ! -f "$out/audit/${d}_-1.json" ]]; then python -u scale_v15.py "$out/audit" "$d" -1 > "$out/audit_${d}.log" 2>&1 || { tail -12 "$out/audit_${d}.log"; status=1; }; fi
done
for r in 0 1 2; do for d in gc ucy; do
  if [[ ! -f "$out/scale/${d}_${r}.json" ]]; then python -u scale_v15.py "$out/scale" "$d" "$r" > "$out/scale_${d}_${r}.log" 2>&1 || { tail -12 "$out/scale_${d}_${r}.log"; status=1; }; fi
done; done
python -m unittest discover -p 'test_*.py' -v > "$out/tests.txt" 2>&1
tail -4 "$out/tests.txt"
exit "$status"
