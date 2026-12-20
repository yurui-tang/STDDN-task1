#!/usr/bin/env bash
# Separate processes and warmups; none of the external clips drive timing.
set -euo pipefail
root=$(cd "$1" && pwd)
source src/stddn/env_task1.sh
launch=(); if command -v gpu-run >/dev/null;then launch=(gpu-run);fi
for rep in 0 1 2 3 4;do
 for mode in entry window;do
  log="$root/late/logs/time-$mode-$rep"
  "${launch[@]}" python -u timing_v21.py "$root" "$rep" "$mode" >"$log" 2>&1 || { tail -c 1000 "$log";exit 1; }
  tail -c 240 "$log"
 done
done
