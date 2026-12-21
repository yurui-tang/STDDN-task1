#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export EXT=$PWD TASK1_HOME=$(dirname "$PWD")
source code/env_task1.sh
for d in gc ucy eth hotel; do python -u extend_scratch.py "$EXT/run" "$d"; done
echo SCRATCH_COMPLETE
