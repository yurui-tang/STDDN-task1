from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from compare_edge_state_policy import run_one


def main(args):
    results = []
    for dataset in args.datasets:
        item_args = argparse.Namespace(
            dataset=dataset,
            checkpoint=args.checkpoint,
            threshold=args.threshold,
            max_age=args.max_age,
            seed=args.seed,
        )
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        baseline = run_one(item_args, "baseline")
        learned = run_one(item_args, "learned_edge_interaction_state")
        results.append({"dataset": dataset, "baseline": baseline, "learned": learned})
        print(json.dumps({"dataset": dataset, "baseline": baseline, "learned": learned}, ensure_ascii=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--datasets", nargs="+", default=["ucy", "eth", "hotel"])
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--max-age", type=int, default=8)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out", default="experiment_results/edge_state_v4/cross_dataset_smoke.json")
    main(parser.parse_args())