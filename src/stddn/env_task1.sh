#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PROJECT_ROOT
export TASK1_HOME="${TASK1_HOME:-$(cd "$PROJECT_ROOT/../../.." && pwd)}"
export PATH=/usr/local/cuda/bin:$PATH
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export LD_LIBRARY_PATH=/opt/hpcx/ucx/lib:/opt/hpcx/ucc/lib:/opt/hpcx/ompi/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$PROJECT_ROOT:$TASK1_HOME/deps:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"
