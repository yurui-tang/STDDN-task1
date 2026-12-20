#!/usr/bin/env bash
# Usage: bash scripts/run_v21.sh /absolute/existing/v20/run /absolute/archived/late/external
set -euo pipefail
root=$(cd "$1" && pwd); mkdir -p "$root/late/"{logs,external}
cp "$2"/late* "$root/late/external/"
source src/stddn/env_task1.sh
launch=(); if command -v gpu-run >/dev/null;then launch=(gpu-run);fi
for seed in 1901 1902 1903;do
 for task in fit entry window;do
  if [[ $task == window && $seed != 1901 ]]; then continue;fi
  log="$root/late/logs/$task$seed"
  "${launch[@]}" python -u boundary_v21.py "$root" "$seed" "$task" >"$log" 2>&1 || { tail -c 1200 "$log";exit 1; }
  tail -c 260 "$log"
 done
done
