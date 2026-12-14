from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from compare_edge_state_policy import build_config, run_one
from st_supervisor import Trainer


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    baseline = run_one(args, "baseline")
    learned = []
    for threshold in args.thresholds:
        args.threshold = threshold
        learned.append(run_one(args, "learned_edge_interaction_state"))
        learned.append(run_one(args, "learned_edge_interaction_state_local"))
    result = {"dataset": args.dataset, "checkpoint": str(Path(args.checkpoint).resolve()), "baseline": baseline, "learned": learned}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gc", "ucy", "eth", "hotel"], default="gc")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.50, 0.70, 0.80, 0.90, 0.95, 0.99])
    parser.add_argument("--max-age", type=int, default=8)
    parser.add_argument("--disable-topology-refresh", action="store_true")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out", default="experiment_results/edge_state_v4/gc_sweep.json")
    run(parser.parse_args())