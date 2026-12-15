#!/usr/bin/env bash
# Run inside a Linux git checkout next to the extracted private assets.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/src/stddn/env_task1.sh"
python - <<'PY'
from pathlib import Path
import json, hashlib, os
import torch
import dill, tensorboardX, easydict
assert torch.cuda.is_available(), 'A CUDA-capable PyTorch environment is required'
assets = Path(os.environ['TASK1_HOME'])
models = assets/'outputs'/'paper_models'
checks = json.loads((models/'sha256.json').read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
assert len(checks)==20
for key, digest in checks.items():
    assert sha(models/key)==digest, key
for name in ['gc','hotel','eth','ucy']:
    assert sha(assets/'experiments'/f'{name}_10/train/best_model.pth')==checks[f'{name}_10.pth']
for name in ['data_origin','experiments']:
    src = assets/name
    target = Path(name)
    assert src.is_dir(), src
    if not target.exists():
        target.symlink_to(src, target_is_directory=True)
    assert target.samefile(src), f'Existing {target} differs from {src}'
for name in ['records','dataset_built']:
    Path(name).mkdir(exist_ok=True)
for path in models.glob('*_83?.pt'):
    dest = Path('records')/path.name
    if not dest.exists():
        dest.symlink_to(path)
    assert sha(dest)==checks[path.name], dest
print('CUDA',torch.__version__,torch.cuda.get_device_name(),'verified 20 weight files')
PY
python -m unittest test_response test_depth test_clock_v6 test_interval_v7 test_state_v7 test_training_reuse
python build_missing_cache.py gc ucy eth hotel
