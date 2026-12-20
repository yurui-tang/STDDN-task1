#!/bin/bash
# From a prepared V18 working directory containing r and the final/ development outputs.
set -euo pipefail
root=$PWD
mkdir -p final/logs
if ! test -f final/selection.json;then python w/scripts/select_v22.py final;fi
best=$(python -c 'import json;print(json.load(open("final/selection.json"))["winner"])')
others=$(python -c 'import json;print(" ".join(json.load(open("final/selection.json"))["controls"]))')
run(){ log=final/logs/"$1"; shift; echo "BEGIN $log"; gpu-run bash r python -u "$@" >"$log" 2>&1 || { tail -c 1200 "$log"; exit 1; };tail -c 300 "$log"; }
for s in 1902 1903;do run fit$s axis_v22.py "$root" "$s" "$best";done
for s in 1901 1902 1903;do
 controls=''; if [[ $s == 1901 ]];then controls=$others;fi
 for p in entry window;do run test$p$s bench_v22.py "$root" test "$s" "$p" "$best" $controls; done
done
for i in 0 1 2 3 4;do
 for p in entry window;do if ! test -f final/time_$p/eth_$i.json;then run time$p$i bench_v22.py "$root" time "$i" "$p" "$best";fi;done
done
for p in entry window; do run gates$p gates_v22.py "$root" "$p" "$best";done
echo DONE
