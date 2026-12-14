"""Benchmark baseline and adaptive STDDN inference refresh schedules."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

from st_supervisor import Trainer


def first_active_start(data, requested_start: int) -> int:
    active = torch.isfinite(data.position).all(dim=-1).any(dim=-1)
    candidates = torch.nonzero(active[0, requested_start:], as_tuple=False).flatten()
    if candidates.numel() == 0:
        return requested_start
    return requested_start + int(candidates[0].item())


def build_config(dataset: str, policy: str, interval: int, strict: bool, dependency_layers: int) -> EasyDict:
    config_path = Path("configs") / f"{dataset}.yaml"
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    seed = config["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    config.update(
        {
            "dataset": dataset,
            "mode": "test",
            "refresh_policy": policy,
            "refresh_interval": interval,
            "refresh_pos_threshold": 1.00,
            "refresh_vel_threshold": 1.50,
            "refresh_acc_threshold": 1.50,
            "refresh_min_interval": 2,
            "strict_coverage": strict,
            "refresh_dependency_layers": int(dependency_layers),
            "query_intervals": (8, 8, 9),
            "cache_count": 2,
            "exp_name": f"benchmark_{dataset}_{policy}_{interval}",
        }
    )
    return EasyDict(config)


def run(dataset: str, policy: str, interval: int, strict: bool, dependency_layers: int) -> dict:
    config = build_config(dataset, policy, interval, strict, dependency_layers)
    agent = Trainer(config)
    elapsed = []
    refresh_stats = []
    start_frames = []
    for val_data in agent.finetune_valid_list:
        val_data = agent.to_batch(val_data)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_frame = first_active_start(val_data, config.skip_frames)
        start_frames.append(start_frame)
        start = time.perf_counter()
        with torch.no_grad():
            trajectory, _, _ = agent.model.simulate(
                val_data, t_start=start_frame
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)
        refresh_stats.append(getattr(agent.model, "last_refresh_stats", {}))
        agent.batch_to_data(val_data)
        del trajectory
    result = {
        "dataset": dataset,
        "policy": policy,
        "interval": interval,
        "strict_coverage": strict,
        "requested_start": config.skip_frames,
        "actual_start_frames": start_frames,
        "simulate_seconds": elapsed,
        "refresh_stats": refresh_stats,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gc", "ucy", "eth", "hotel"], required=True)
    parser.add_argument("--policy", choices=["baseline", "periodic", "adaptive", "target_adaptive", "target_periodic"], required=True)
    parser.add_argument("--interval", type=int, default=8)
    parser.add_argument("--strict-coverage", action="store_true")
    parser.add_argument("--dependency-layers", type=int, default=2)
    args = parser.parse_args()
    run(args.dataset, args.policy, args.interval, args.strict_coverage, args.dependency_layers)


if __name__ == "__main__":
    main()





