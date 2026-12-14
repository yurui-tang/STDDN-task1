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


def build_config(dataset: str, policy: str, interval: int, strict: bool, dependency_layers: int, max_cache_age: int | None, position_error_budget: float, graph_risk_weight: float, risk_event_interval: int = 1, risk_graph_interval: int = 1, risk_check_interval: int = 1, safety_distance: float = 0.5, safety_risk_weight: float = 0.0) -> EasyDict:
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
            "refresh_min_interval": 8 if policy == "error_budget_feature_sparse" else 2,
            "strict_coverage": strict,
            "refresh_dependency_layers": int(dependency_layers),
            "max_cache_age": max_cache_age,
            "position_error_budget": position_error_budget,
        "graph_risk_weight": graph_risk_weight,
            "drift_position_weight": 0.05,
            "drift_velocity_weight": 0.10,
            "drift_acceleration_weight": 0.25,
            "drift_goal_weight": 1.0,
            "graph_risk_weight": graph_risk_weight,
            "risk_event_interval": risk_event_interval,
            "risk_graph_interval": risk_graph_interval,
            "risk_check_interval": risk_check_interval,
            "safety_distance": safety_distance,
            "safety_risk_weight": safety_risk_weight,
            "query_intervals": (8, 8, 9),
            "refresh_schedule_intervals": (8, 8, 9) if policy in {"paper_sparse", "paper_feature_sparse", "paper_feature_sparse_local", "paper_feature_sparse_local_full_decode"} else None,
            "cache_count": 2,
            "exp_name": f"{dataset}_{config['valid_steps']}",
        }
    )
    return EasyDict(config)


def run(dataset: str, policy: str, interval: int, strict: bool, dependency_layers: int, max_cache_age: int | None, position_error_budget: float, graph_risk_weight: float, risk_event_interval: int, risk_graph_interval: int, risk_check_interval: int, safety_distance: float, safety_risk_weight: float) -> dict:
    config = build_config(dataset, policy, interval, strict, dependency_layers, max_cache_age, position_error_budget, graph_risk_weight, risk_event_interval, risk_graph_interval, risk_check_interval, safety_distance, safety_risk_weight)
    agent = Trainer(config)
    agent.model.eval()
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
        with torch.inference_mode():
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
        "position_error_budget": position_error_budget,
        "graph_risk_weight": graph_risk_weight,
        "risk_event_interval": risk_event_interval,
        "risk_graph_interval": risk_graph_interval,
        "risk_check_interval": risk_check_interval,
        "safety_distance": safety_distance,
        "safety_risk_weight": safety_risk_weight,
        "refresh_stats": refresh_stats,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gc", "ucy", "eth", "hotel"], required=True)
    parser.add_argument("--policy", choices=["baseline", "periodic", "adaptive", "target_adaptive", "target_periodic", "target_adaptive_safe", "paper_sparse", "paper_feature_sparse", "paper_feature_sparse_local", "paper_feature_sparse_local_full_decode", "error_budget_feature_sparse", "risk_budget_feature_sparse", "risk_budget_global_feature_sparse"], required=True)
    parser.add_argument("--interval", type=int, default=8)
    parser.add_argument("--strict-coverage", action="store_true")
    parser.add_argument("--dependency-layers", type=int, default=2)
    parser.add_argument("--max-cache-age", type=int, default=None)
    parser.add_argument("--position-error-budget", type=float, default=0.01)
    parser.add_argument("--graph-risk-weight", type=float, default=0.25)
    parser.add_argument("--risk-event-interval", type=int, default=1)
    parser.add_argument("--risk-graph-interval", type=int, default=1)
    parser.add_argument("--risk-check-interval", type=int, default=1)
    parser.add_argument("--safety-distance", type=float, default=0.5)
    parser.add_argument("--safety-risk-weight", type=float, default=0.0)
    args = parser.parse_args()
    run(args.dataset, args.policy, args.interval, args.strict_coverage, args.dependency_layers, args.max_cache_age, args.position_error_budget, args.graph_risk_weight, args.risk_event_interval, args.risk_graph_interval, args.risk_check_interval, args.safety_distance, args.safety_risk_weight)


if __name__ == "__main__":
    main()





