#!/usr/bin/env bash
set -euo pipefail
export PROJECT_ROOT=/root/STDDN_i1_risk_calibrated_20261214
export PATH=/usr/local/cuda/bin:$PATH
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`nexport LD_LIBRARY_PATH=/opt/hpcx/ucx/lib:/opt/hpcx/ucc/lib:/opt/hpcx/ompi/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"
