#!/usr/bin/env bash
# Run under a PyTorch CUDA environment in a new working directory containing
# Datasets/, models/, src/Model/ and the three x23_*.py files. Never run a
# speed trial simultaneously with fitting, profiling, or another GPU worker.
set -euo pipefail
if [[ "${1:-all}" == all ]]; then
  python -u x23_core.py
  python -u x23_fit.py
fi
test "$(find run -name '*.pt' | wc -l)" -eq 48
for rep in 0 1 2 3 4; do
  nvidia-smi --query-gpu=name,memory.used,utilization.gpu,temperature.gpu,driver_version --format=csv
  python -u x23_bench.py "$rep"
done
