#!/usr/bin/env bash
# From the repository root: bash scripts/run_v20.sh /absolute/new/run /absolute/archived/external
set -euo pipefail
repo=$(pwd); run=${1:?new run directory}; mkdir "$run"; root=$(cd "$run" && pwd)
mkdir "$root"/{collect,weights,external,logs}
if [[ -n ${2:-} ]]; then cp "$2"/*.npy "$2"/sources*.json "$root/external/"; else
 for v in 18 19 20;do python "scripts/external_v$v.py" "$root/external";done
fi
source "$repo/src/stddn/env_task1.sh"
run_gpu() {
 local log=$1;shift
 if command -v gpu-run >/dev/null;then gpu-run python -u "$@" >"$root/logs/$log" 2>&1;else python -u "$@" >"$root/logs/$log" 2>&1;fi
 tail -c 330 "$root/logs/$log"
}
scenes=(eth ucy gc hotel); a=(gate bi03 bi08 uni01 uni03 uni08); b=(030 bottleneck corridor corner); u=()
for p in "$root"/external/uo*.npy;do u+=("$(basename "$p" .npy)");done
[[ ${#u[@]} == 9 ]]
for d in "${scenes[@]}"; do
 run_gpu collect-$d collect_v18.py $d "$root/collect"
 for seed in 1801 1802 1803;do run_gpu train-$d-$seed learn_v18.py $d "$root" $seed feature force impulse;done
 run_gpu qtrain-$d learn_v19.py $d "$root" 1901
 run_gpu lift-$d lift_v20.py $d "$root" 1901
 for rep in 0 1 2 3 4;do
  run_gpu main-$d-$rep bench_v18.py $d "$root" main --rep $rep
  run_gpu qm-$d-$rep bench_v19.py $d "$root" qmain --rep $rep
  run_gpu lm-$d-$rep bench_v20.py $d "$root" lmain --rep $rep --methods live features_8 base wide orbit lift lift-delta-16
 done
 run_gpu entry-$d bench_v18.py $d "$root" entry --protocol entry --rounds 0
 run_gpu qe-$d bench_v19.py $d "$root" qentry --protocol entry --rounds 0
 for s in 1802 1803;do run_gpu seed-$d-$s bench_v18.py $d "$root" seed$s --rounds 0 --seed $s --methods live base feature force impulse;done
 run_gpu risk-$d bench_v20.py $d "$root" risk --rounds 0 --methods live old old-off old-dense old-dense-off base lift
 run_gpu schedule-$d schedule_v20.py "$root" $d
 run_gpu mix-$d interaction_v20.py "$root" $d
 run_gpu active-$d active_v20.py "$root" $d
 if [[ $d == eth ]];then run_gpu diag-$d check_v19.py $d "$root" "${a[@]}" "${b[@]}";else run_gpu diag-$d check_v19.py $d "$root";fi
done
external() { local v=$1 phase=$2;shift 2;run_gpu "$phase" bench_v$v.py eth "$root" "$phase" --rounds 0 --external "$@"; }
external 18 held "${a[@]}"
external 18 held_entry "${a[@]}" --protocol entry
for s in 1802 1803;do external 18 held$s "${a[@]}" --seed $s --methods live base feature force impulse;done
external 19 qseen "${a[@]}"
external 19 qfinal "${b[@]}"
external 19 qfinal_entry "${b[@]}" --protocol entry
external 20 uo "${u[@]}"
external 20 uo_entry "${u[@]}" --protocol entry --methods live features_8 base wide orbit lift lift-delta-16
for s in 1902 1903;do
 run_gpu uotrain-$s learn_v19.py eth "$root" $s wide orbit
 run_gpu uolift-$s lift_v20.py eth "$root" $s
 external 20 uo$s "${u[@]}" --seed $s --methods live base wide orbit lift
done
cd "$repo";python scripts/audit_v20.py "$root" "$root/audit"
