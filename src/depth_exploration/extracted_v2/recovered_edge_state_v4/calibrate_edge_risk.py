"""Calibrate the edge-state risk head on held-out validation scenes."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from edge_interaction_state_update import EdgeInteractionStateUpdater
from train_edge_interaction_state import build_trainer, gather_neighbor_states
from train_interaction_state import interaction_embedding, move_data


def collect_validation_pairs(trainer, max_items: int) -> dict[str, torch.Tensor]:
    teacher = trainer.model.pre_model.eval()
    device = next(teacher.parameters()).device
    records = []
    for item_index, raw_data in enumerate(trainer.finetune_valid_list[:max_items]):
        batch = trainer.to_batch(raw_data)
        move_data(batch, device)
        with torch.no_grad():
            for step in range(batch.self_features.shape[1] - 1):
                current = interaction_embedding(teacher, batch, step)
                following = interaction_embedding(teacher, batch, step + 1)
                valid = (
                    batch.mask_p[:, step].bool()
                    & batch.mask_p[:, step + 1].bool()
                    & torch.isfinite(current).all(dim=-1)
                    & torch.isfinite(following).all(dim=-1)
                )
                if not valid.any():
                    continue
                neighbor_states = gather_neighbor_states(current, batch.near_ped_idx[:, step])
                records.append(
                    {
                        "cached": current[valid].float().cpu(),
                        "self": batch.self_features[:, step][valid].float().cpu(),
                        "ped": batch.ped_features[:, step][valid].float().cpu(),
                        "mask": batch.neigh_ped_mask[:, step][valid].bool().cpu(),
                        "neighbor": neighbor_states[valid].float().cpu(),
                        "age": torch.ones((int(valid.sum().item()), 1)),
                        "target": (following - current)[valid].float().cpu(),
                    }
                )
        move_data(batch, "cpu")
        print(json.dumps({"validation_item": item_index, "pairs_so_far": sum(x["cached"].shape[0] for x in records)}))
    if not records:
        raise RuntimeError("No validation pairs were collected")
    return {key: torch.cat([record[key] for record in records], dim=0) for key in records[0]}


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = labels == 1
    negatives = labels == 0
    positive_count = int(positives.sum())
    negative_count = int(negatives.sum())
    if positive_count == 0 or negative_count == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels == 1)
    fp = np.cumsum(sorted_labels == 0)
    distinct = np.r_[True, scores[order][1:] != scores[order][:-1]]
    tpr = np.r_[0.0, (tp[distinct] / positive_count), 1.0]
    fpr = np.r_[0.0, (fp[distinct] / negative_count), 1.0]
    return float(np.trapz(tpr, fpr))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int((labels == 1).sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    cumulative = np.cumsum(sorted_labels == 1)
    precision = cumulative / np.arange(1, len(labels) + 1)
    return float((precision * (sorted_labels == 1)).sum() / positives)


def threshold_rows(labels: np.ndarray, scores: np.ndarray, thresholds: list[float]) -> list[dict[str, float | int]]:
    rows = []
    for threshold in thresholds:
        predicted = scores >= threshold
        tp = int(np.logical_and(predicted, labels == 1).sum())
        fp = int(np.logical_and(predicted, labels == 0).sum())
        fn = int(np.logical_and(~predicted, labels == 1).sum())
        tn = int(np.logical_and(~predicted, labels == 0).sum())
        rows.append({
            "threshold": threshold,
            "predicted_positive_rate": float(predicted.mean()),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })
    return rows


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    trainer = build_trainer(args.dataset)
    records = collect_validation_pairs(trainer, args.max_items)
    device = next(trainer.model.parameters()).device
    updater = EdgeInteractionStateUpdater.load_checkpoint(args.checkpoint, device=device)
    updater.eval()
    with torch.no_grad():
        _, predicted_delta, predicted_risk = updater(
            records["cached"].to(device),
            records["self"].to(device),
            records["ped"].to(device),
            records["mask"].to(device),
            records["neighbor"].to(device),
            records["age"].to(device),
        )
    target_norm = records["target"].norm(dim=-1).numpy()
    labels = (target_norm > updater.risk_delta_threshold).astype(np.int64)
    scores = predicted_risk.squeeze(-1).cpu().numpy()
    result = {
        "dataset": args.dataset,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "num_pairs": int(labels.size),
        "positive_rate": float(labels.mean()),
        "target_delta_norm_mean": float(target_norm.mean()),
        "target_delta_norm_p50": float(np.quantile(target_norm, 0.50)),
        "target_delta_norm_p90": float(np.quantile(target_norm, 0.90)),
        "target_delta_norm_p95": float(np.quantile(target_norm, 0.95)),
        "target_delta_norm_p99": float(np.quantile(target_norm, 0.99)),
        "risk_score_mean": float(scores.mean()),
        "risk_score_p50": float(np.quantile(scores, 0.50)),
        "risk_score_p90": float(np.quantile(scores, 0.90)),
        "risk_score_p95": float(np.quantile(scores, 0.95)),
        "risk_score_p99": float(np.quantile(scores, 0.99)),
        "roc_auc": roc_auc(labels, scores),
        "pr_auc": average_precision(labels, scores),
        "brier": float(np.mean((scores - labels) ** 2)),
        "thresholds": threshold_rows(labels, scores, args.thresholds),
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gc", "ucy", "eth", "hotel"], default="gc")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--max-items", type=int, default=8)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.50, 0.70, 0.80, 0.90, 0.95, 0.97, 0.98, 0.99])
    parser.add_argument("--out", default="experiment_results/edge_state_v3/gc_risk_calibration.json")
    run(parser.parse_args())