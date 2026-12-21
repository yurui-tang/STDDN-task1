#!/bin/bash
# Stage only explicit model inputs, no credential files or unrelated workspaces.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p inputs/v18/late/{pool,birth}/weights inputs/code/{experiments,records}
for d in gc ucy eth hotel; do
  mkdir -p "inputs/code/experiments/${d}_10/train"
  cp "code/experiments/${d}_10/train/best_model.pth" "inputs/code/experiments/${d}_10/train/"
  cp "code/records/${d}_830.pt" inputs/code/records/
done
cp -r ../v18/collect inputs/v18/
mkdir -p inputs/v18/late/weights
cp ../v18/late/weights/eth_{pool,birth}_*.{json,pt} inputs/v18/late/weights/
for k in pool birth; do cp ../v18/late/$k/weights/eth_wide_*.json inputs/v18/late/$k/weights/; done
cp ../v18/late/transitions.{json,pt} inputs/v18/late/
cp ../v18/final/release.pt inputs/v18/
cp -rL code/data_origin inputs/code/
mkdir -p inputs/sp
cp -r sp/{configs,models,utils,data,data_origin,easydict} inputs/sp/
cp sp/{gc,ucy}_{multi300,t}.pt sp/{gc,ucy}_t.pt.json sp/{probe_spdiff,rollout_spdiff,single_frame,spdiff_cache,transport_v8,quotient_v19,transfer_v22,v22_export}.py inputs/sp/
tar --exclude='__pycache__' --exclude='*.pyc' -czf inputs.tgz inputs
