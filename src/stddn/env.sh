#!/usr/bin/env bash
export PROJECT_ROOT=/root/STDDN_on_demand
export VIRTUAL_ENV=/root/venvs/stddn
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export LD_LIBRARY_PATH=/opt/hpcx/ucx/lib:/opt/hpcx/ucc/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$VIRTUAL_ENV/lib/python3.10/site-packages:$PROJECT_ROOT:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"
