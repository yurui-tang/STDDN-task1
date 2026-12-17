"""Matched-cadence follow-up. Append new recordings using unchanged ETΗ input conversion."""

from pathlib import Path
import sys
from both_v15 import run
from new_v15 import main
import new_v15
from benchmark_clock_v6 import sha


def compare(args, tr, scene, start, clip):
    args.script_fair = sha("fair_v15.py")
    args.methods = "live retain_8 free_8 dual_8 both_8 retain_12 both_12".split()
    run(args, tr, scene, start, clip)


if __name__ == "__main__":
    new_v15.run = compare
    main(Path(sys.argv[1]), Path(sys.argv[2]))
