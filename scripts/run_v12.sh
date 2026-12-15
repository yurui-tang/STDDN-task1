#!/usr/bin/env bash
# Pass a new output folder. Run under gpu-run if available on the host.
set -euo pipefail
folder=$(realpath -m "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$folder"/{main,extra,entry,factors}
run(){
  local phase=$1 d=$2 rep=$3
  shift 3
  python -u benchmark_topology.py "$d" "$folder/$phase" --rep "$rep" "$@" > "$folder/${phase}_${d}_$rep.log" 2>&1 || { tail -28 "$folder/${phase}_${d}_$rep.log"; return 1; }
  echo "done $phase $d $rep"
}
for rep in 0 1 2; do
  for d in gc eth ucy hotel; do
    run main "$d" "$rep" --rounds 2 --methods live features_4 response_12 retain_12 retain_24 retain_48 response_24 joint_12
  done
  run extra gc "$rep" --clips 760 1000 1100 1280 1560 1880 1976 2040 2284 --rounds 2 --methods live features_4 response_12 retain_12 retain_24
  run extra hotel "$rep" --clips 5418 --rounds 2 --methods live features_4 response_12 retain_12 retain_24
done
for d in gc eth ucy hotel; do
  run factors "$d" 0 --rounds 2 --methods live locked_12 degree_12 radial_12 linear_12 plain_12 atlas_12 retain_12
  run entry "$d" 0 --rounds 2 --injection entry --methods live old response_12 retain_12 retain_24 retain_48
done
