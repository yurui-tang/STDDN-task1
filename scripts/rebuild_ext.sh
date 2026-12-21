#!/bin/bash
# Invoke in the unpacked archive's source folder. Target must be a NEW directory.
set -euo pipefail
src=$(pwd)
raw="${1:?first argument: full path to extracted evidence directory}"
base="${2:?second argument: full path to new work directory}"
[[ "$base" == /* && "$raw" == /* && ! -e "$base" && -d "$raw/inputs/code" ]]
mkdir "$base"
mkdir -p "$base/v22ext/"{run,spout} "$base/v18/final"
cp -R "$raw/inputs/v18/." "$base/v18/"
cp -R "$raw/primary/weights" "$base/v18/final/"
cp "$raw/primary/release.json" "$raw/inputs/v18/release.pt" "$base/v18/final/"
cp -R "$raw/inputs/sp" "$base/v22ext/sp"
cp "$src/src/transfer/transfer_v22.py" "$base/v22ext/sp/"
cp -R "$src/src/stddn" "$base/v22ext/code"
cp -R "$raw/inputs/code/." "$base/v22ext/code/"
cp "$src/scripts/"extend_*.sh "$src/scripts/prepare_sp_ext.py" "$base/v22ext/"
mkdir -p "$base/v22ext/code/dataset_built"
cd "$base/v22ext"
( export TASK1_HOME="$base"; source code/env_task1.sh; python build_missing_cache.py gc ucy eth hotel )
for stage in fit dd bench sp replay scratch route clean factor; do
  bash "extend_$stage.sh" >"$stage.log" 2>&1 || { tail -c 1200 "$stage.log"; exit 1; }
done
