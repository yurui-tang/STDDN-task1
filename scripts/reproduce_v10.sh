#!/usr/bin/env bash
# From the restored STDDN root, with dependencies activated. One benchmark at a time.
set -euo pipefail
run() {
  local group=$1 d=$2 i=$3
  shift 3
  mkdir -p "$group"
  echo "$group $d $i"
  python -u benchmark_topology.py "$d" "$group" --rounds 2 --rep "$i" "$@" > "$group/${d}_${i}.log" 2>&1 || { tail -20 "$group/${d}_${i}.log"; exit 1; }
}
case "${1:-all}" in
  main|all)
    for i in 0 1 2; do for d in gc ucy eth hotel; do
      run confirm "$d" "$i" --methods live features messages temporal joint oracleh direct features_4 joint_4 features_8 joint_8 features_12 joint_12 features_24 joint_24
    done; done ;;&
  extended|all)
    opts=(--methods live features messages temporal joint oracleh direct features_4)
    for i in 0 1 2; do
      run extra gc "$i" --clips 1000 1560 760 1100 1280 1880 1976 2040 2284 "${opts[@]}"
      run extra hotel "$i" --clips 5418 "${opts[@]}"
    done ;;&
  original|all)
    for i in 0 1 2; do for d in gc ucy eth hotel; do
      run entry "$d" "$i" --injection entry --methods live old features joint features_4 oracleh
    done; done ;;&
  training|all)
    for i in 831 832; do for d in gc ucy eth hotel; do
      if [[ ! -f records/${d}_$i.pt ]]; then
        python -u transport_v8.py "$d" "records/${d}_$i.pt" --seed "$i" > "records/${d}_${i}_train.log" 2>&1
      fi
      run seeds "$d" "$i" --student "$i" --methods live features direct joint
    done; done ;;
esac
