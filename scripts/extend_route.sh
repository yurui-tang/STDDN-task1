#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export EXT=$PWD TASK1_HOME=$(dirname "$PWD")
source code/env_task1.sh
for d in gc ucy eth hotel; do
 if [[ ! -f "$EXT/run/$d/route.json" ]]; then python -u extend_route.py "$EXT/run" "$d"; fi
done
echo ROUTE_COMPLETE
