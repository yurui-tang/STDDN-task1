#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export EXT=$PWD TASK1_HOME=$(dirname "$PWD")
source code/env_task1.sh
for d in eth gc ucy hotel; do
 python -u extend_fit.py "$EXT/run" "$TASK1_HOME/v18" "$d" 1901 1902 1903
done
echo FIT_COMPLETE
