#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export EXT=$PWD TASK1_HOME=$(dirname "$PWD")
source code/env_task1.sh
python -u extend_clean.py "$EXT/run"
