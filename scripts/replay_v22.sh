#!/usr/bin/env bash
# Run from the repository. Requires an existing validated V21 setup, and a NEW output directory.
# Usage: TASK1_HOME=/path/to/assets bash scripts/replay_v22.sh /path/to/v21/raw /path/to/release/final/external /new/job
set -euo pipefail
repo=$PWD
prev=$(cd "$1" && pwd); ext=$(cd "$2" && pwd)
mkdir "$3"; root=$(cd "$3" && pwd); cd "$root"
ln -s "$repo" w
ln -s "$prev/collect" collect
ln -s "$prev/late" late
mkdir -p final/{logs,weights,external}
cp late/weights/*.pt final/weights/
cp late/external/late* "$ext"/test* "$ext"/excluded.json final/external/
cat >r <<'RUN'
#!/bin/bash
set -euo pipefail
export RUNROOT=$PWD
source w/src/stddn/env_task1.sh
exec "$@"
RUN
if ! command -v gpu-run >/dev/null;then
  echo 'No GPU lock helper: use only on an idle dedicated GPU.'
  gpu-run(){ "$@"; }; export -f gpu-run
fi
for group in screen extra; do
 if [[ $group == screen ]]; then
  list='axis gram rotate diag open soft axisbirth axisbridge';methods=''
 else
  list='release phase phaseentry phasewindow phaseiso bridge grambridge meanbridge';methods=$list
 fi
 gpu-run bash r python -u axis_v22.py "$root" 1901 $list >final/logs/${group}fit 2>&1
 for policy in entry window;do
  gpu-run bash r python -u bench_v22.py "$root" "$group" 1901 "$policy" $methods >final/logs/$group$policy 2>&1
 done
done
python w/scripts/select_v22.py final
python -c 'import json; assert json.load(open("final/selection.json"))["winner"]=="phase", "Selection differs from archived study. Stop before comparing on test data."'
bash w/scripts/finish_v22.sh
bash w/scripts/secondary_v22.sh
