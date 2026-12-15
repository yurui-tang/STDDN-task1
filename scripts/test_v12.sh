#!/usr/bin/env bash
# Invoke after run_v12 with two unmodified text files, zara1.txt and zara2.txt.
set -euo pipefail
input=$(realpath "$1")
output=$(realpath -m "$2")
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/src/stddn/env_task1.sh"
mkdir -p "$output"/{zara,check}
python -m unittest discover -p 'test_*.py' -v > "$output/tests.log" 2>&1 || { tail -30 "$output/tests.log"; exit 1; }
for d in gc eth ucy hotel; do
  python -u check_chart.py "$d" "$output/check" > "$output/$d.check.log" 2>&1 || { tail -26 "$output/$d.check.log"; exit 1; }
  echo "check $d complete"
done
for rep in 0 1 2; do
  python -u zara_v12.py "$input" "$output/zara" "$rep" > "$output/$rep.zara.log" 2>&1 || { tail -26 "$output/$rep.zara.log"; exit 1; }
  echo "zara $rep complete"
done
