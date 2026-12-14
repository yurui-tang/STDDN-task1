#!/usr/bin/env bash
# Run in a Python environment with CUDA and the upstream dependencies.
# Example: bash scripts/reproduce_spdiff.sh /tmp/spdiff-v6-new
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
dst=${1:?Provide a new directory for a dedicated SPDiff clone}
if [[ -e $dst ]]; then echo 'Destination already exists' >&2; exit 2; fi
upstream=ee3c9f1418452024008bf0140a960e0c61f94057
git clone --no-checkout https://github.com/tsinghua-fib-lab/SPDiff.git "$dst"
cd "$dst"
git checkout --detach "$upstream"
test "$(git rev-parse HEAD)" = "$upstream"
cp "$repo"/src/transfer/*.py "$repo/src/stddn/refresh_clock.py" .
export PYTHONPATH="$PWD"
mkdir probes
python compat_spdiff.py
run_probe() {
    local label=$1 script=$2
    shift 2
    local p=probes/${d}_${label}
    python -u "$script" --dataset "$d" --out "$p.json" "$@" > "$p.log" 2>&1 || { tail -c 2000 "$p.log"; exit 1; }
    echo "Wrote $p.json"
}
for d in gc ucy; do
    run_probe sample probe_spdiff.py
    run_probe rollout rollout_spdiff.py
    run_probe transfer transfer_clock.py
    run_probe train train_multiframe.py
    run_probe extended transfer_clock.py --weights multi300 --extended
    run_probe reverse rollout_spdiff.py --weights multi300 --direct --offset 1
    for s in 778 779; do
        run_probe "seed$s" transfer_clock.py --weights multi300 --extended --confirm --seed "$s"
    done
done
