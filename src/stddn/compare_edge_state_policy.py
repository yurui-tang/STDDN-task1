"""Compare the baseline with the edge-aware interaction-state policy."""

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
from utils import metrics as METRIC


def first_active_start(data, requested_start: int) -> int:
    active = torch.isfinite(data.position).all(dim=-1).any(dim=-1)
    candidates = torch.nonzero(active[0, requested_start:], as_tuple=False).flatten()
    return requested_start + int(candidates[0].item()) if candidates.numel() else requested_start


def build_config(
    dataset: str,
    policy: str,
    checkpoint: str | None,
    threshold: float,
    max_age: int,
    risk_fraction: float = 0.0,
    topology_turnover_threshold: float = 0.5,
    topology_patience: int = 2,
    check_interval: int = 1,
    rebuild_on_topology: bool = True,
) -> EasyDict:
    with open(Path("configs") / f"{dataset}.yaml", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config.update(
        {
            "dataset": dataset,
            "mode": "test",
            "rebuild_dataset": False,
            "refresh_policy": policy,
            "exp_name": f"{dataset}_{config['valid_steps']}",
            "query_intervals": (8, 8, 9),
            "cache_count": 2,
        }
    )
    if checkpoint:
        config.update(
            {
                "interaction_state_checkpoint": str(Path(checkpoint).resolve()),
                "interaction_state_updater_type": "edge",
                "interaction_state_uncertainty_threshold": threshold,
                "interaction_state_max_age": max_age,
                "interaction_state_rebuild_on_topology": True,
                "interaction_state_topology_turnover_threshold": topology_turnover_threshold,
                "interaction_state_topology_patience": topology_patience,
                "interaction_state_check_interval": check_interval,
                "interaction_state_risk_fraction": risk_fraction,
                "interaction_state_dependency_layers": 2,
                "interaction_state_local_refresh": policy == "learned_edge_interaction_state_local",
                "interaction_state_rebuild_on_topology": rebuild_on_topology,
            }
        )
    return EasyDict(config)


def run_one(args: argparse.Namespace, policy: str) -> dict:
    checkpoint = args.checkpoint if policy in {"learned_edge_interaction_state", "learned_edge_interaction_state_local"} else None
    trainer = Trainer(
        build_config(
            args.dataset,
            policy,
            checkpoint,
            args.threshold,
            args.max_age,
            getattr(args, "risk_fraction", 0.0),
            getattr(args, "topology_turnover_threshold", 0.5),
            getattr(args, "topology_patience", 2),
            getattr(args, "check_interval", 1),
            not bool(getattr(args, "disable_topology_refresh", False)),
        )
    )
    trainer.model.eval()
    data = trainer.to_batch(trainer.finetune_valid_list[0])
    start_frame = first_active_start(data, trainer.config.skip_frames)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    begin = time.perf_counter()
    with torch.inference_mode():
        trajectory, _, _ = trainer.model.simulate(data, t_start=start_frame)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - begin

    prediction = trajectory.position
    labels = data.labels[0, ..., :2]
    mask = data.mask_p_pred[0].long()
    finite = torch.isfinite(prediction).all(dim=-1) & torch.isfinite(labels).all(dim=-1)
    valid_mask = (mask == 1) & finite
    if valid_mask.any():
        mae = torch.norm(prediction[valid_mask] - labels[valid_mask], p=2, dim=-1).mean().item()
    else:
        mae = None
    result = {
        "policy": policy,
        "seconds": seconds,
        "start_frame": start_frame,
        "mae": mae,
        "mae_valid_fraction": float(valid_mask.float().mean().item()),
        "prediction_nan_on_label_mask": int(((mask == 1) & ~torch.isfinite(prediction).all(dim=-1)).sum().item()),
        "fde": METRIC.fde_at_label_end(prediction, labels, reduction="mean"),
        "collision": METRIC.collision_count(prediction, 0.5, reduction="sum"),
        "refresh_stats": getattr(trainer.model, "last_refresh_stats", {}),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gc", "ucy", "eth", "hotel"], default="gc")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--max-age", type=int, default=8)
    parser.add_argument("--risk-fraction", type=float, default=0.0)
    parser.add_argument("--topology-turnover-threshold", type=float, default=0.5)
    parser.add_argument("--topology-patience", type=int, default=2)
    parser.add_argument("--check-interval", type=int, default=1)
    parser.add_argument("--disable-topology-refresh", action="store_true")
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    results = [
        run_one(args, "baseline"),
        run_one(args, "learned_edge_interaction_state"),
        run_one(args, "learned_edge_interaction_state_local"),
    ]
    print(json.dumps({"dataset": args.dataset, "results": results}, ensure_ascii=False, indent=2))