#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export EXT=$PWD TASK1_HOME=$(dirname "$PWD")
source code/env_task1.sh
cd "$EXT/sp"
export PYTHONPATH="$PWD:$TASK1_HOME/deps"
python ../prepare_sp_ext.py ../code .
for d in gc ucy; do
 for mode in fit 1901 1902 1903; do python -u transfer_v22.py "$d" "$EXT/spout" "$mode"; done
done
echo TRANSFER_COMPLETE
