#!/bin/bash
set -euo pipefail
root=$PWD
mkdir -p final/supplement/{logs,training}
# A secondary directory shares the original immutable inputs, but not output paths.
for x in collect late;do if ! test -e final/supplement/$x;then ln -s ../../$x final/supplement/$x;fi; done
sub=$root/final/supplement
mkdir -p "$sub"/final/weights
cp final/release.* "$sub"/final/
if ! test -e "$sub"/final/external;then ln -s ../../external "$sub"/final/external;fi
cp final/weights/eth_{phase,pool,birth}_190{2,3}.pt "$sub"/final/weights/
run(){ log="$sub/logs/$1";shift;gpu-run bash r python -u "$@" >"$log" 2>&1 || { tail -c 1100 "$log";exit 1; };tail -c 175 "$log"; }
for s in 1902 1903;do
 run fit$s axis_v22.py "$sub" "$s" release axis phaseiso
 for p in entry window;do run repl$p$s bench_v22.py "$sub" repl "$s" "$p" phase release axis phaseiso;done
done
run equivalence axis_v22.py "$sub" 1901 axis
echo DONE
