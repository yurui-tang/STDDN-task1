#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export EXT=$PWD TASK1_HOME=$(dirname "$PWD")
source code/env_task1.sh
for rep in 0 1 2 3 4 -1; do
 for d in gc ucy eth hotel; do
   python -u extend_bench.py "$EXT/run" "$d" "$rep"
 done
done
echo BENCH_COMPLETE
