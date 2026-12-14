"""Train the edge-aware surrogate for cached pedestrian interaction states."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

from edge_interaction_state_update import EdgeInteractionStateUpdater, edge_state_loss
from st_supervisor import Trainer
from train_interaction_state import interaction_embedding, move_data


def build_trainer(dataset: str) -> Trainer:
    with open(Path("configs") / f"{dataset}.yaml", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config.update(
        {
            "dataset": dataset,
            "mode": "test",
            "rebuild_dataset": False,
            "refresh_policy": "baseline",
            "exp_name": f"{dataset}_{config['valid_steps']}",
        }
    )
    return Trainer(EasyDict(config))


def gather_neighbor_states(states: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    safe_indices = indices.clamp_min(0).clamp_max(states.shape[1] - 1)
    expanded = states.unsqueeze(1).expand(-1, states.shape[1], -1, -1)
    return torch.gather(
        expanded,
        2,
        safe_indices.unsqueeze(-1).expand(*safe_indices.shape, states.shape[-1]),
    )


def collect_pairs(trainer: Trainer, max_batches: int) -> list[dict[str, torch.Tensor]]:
    teacher = trainer.model.pre_model.eval()
    device = next(teacher.parameters()).device
    records: list[dict[str, torch.Tensor]] = []

    for batch_index, batch in enumerate(trainer.finetune_train_loaders[:max_batches]):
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
                neighbor_states = gather_neighbor_states(
                    current,
                    batch.near_ped_idx[:, step],
                )
                current = current[valid].float().cpu()
                target = (following - interaction_embedding(teacher, batch, step))[valid]
                self_features = batch.self_features[:, step][valid].float().cpu()
                ped_features = batch.ped_features[:, step][valid].float().cpu()
                neigh_mask = batch.neigh_ped_mask[:, step][valid].bool().cpu()
                neighbor_states = neighbor_states[valid].float().cpu()
                target = target.float().cpu()
                records.append(
                    {
                        "cached": current,
                        "self": self_features,
                        "ped": ped_features,
                        "mask": neigh_mask,
                        "neighbor": neighbor_states,
                        "age": torch.ones((current.shape[0], 1)),
                        "target": target,
                    }
                )
        move_data(batch, "cpu")
        if batch_index + 1 >= max_batches:
            break

    if not records:
        raise RuntimeError("No valid consecutive interaction states were collected")
    return records


def flatten_records(records: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = records[0].keys()
    return {key: torch.cat([record[key] for record in records], dim=0) for key in keys}


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    trainer = build_trainer(args.dataset)
    records = collect_pairs(trainer, args.max_batches)
    merged = flatten_records(records)
    count = merged["cached"].shape[0]
    split = max(1, int(count * 0.8))
    train_data = {key: value[:split] for key, value in merged.items()}
    valid_data = {key: value[split:] for key, value in merged.items()}
    if valid_data["cached"].shape[0] == 0:
        valid_data = {key: value[-1:] for key, value in merged.items()}

    device = next(trainer.model.parameters()).device
    train_data = {key: value.to(device) for key, value in train_data.items()}
    valid_data = {key: value.to(device) for key, value in valid_data.items()}
    updater = EdgeInteractionStateUpdater(
        interaction_dim=train_data["cached"].shape[-1],
        self_feature_dim=train_data["self"].shape[-1],
        hidden_dim=args.hidden_dim,
        max_delta_norm=args.max_delta_norm,
        risk_delta_threshold=args.risk_delta_threshold,
    ).to(device)
    optimizer = torch.optim.AdamW(updater.parameters(), lr=args.lr, weight_decay=1e-5)
    best_valid = float("inf")
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        updater.train()
        permutation = torch.randperm(train_data["cached"].shape[0], device=device)
        train_loss_sum = 0.0
        for start in range(0, permutation.numel(), args.batch_size):
            index = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            _, delta, risk = updater(
                train_data["cached"][index],
                train_data["self"][index],
                train_data["ped"][index],
                train_data["mask"][index],
                train_data["neighbor"][index],
                train_data["age"][index],
            )
            loss = edge_state_loss(
                delta, risk, train_data["target"][index], updater.risk_delta_threshold
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(updater.parameters(), 5.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * index.numel()

        updater.eval()
        with torch.no_grad():
            _, valid_delta, valid_risk = updater(
                valid_data["cached"],
                valid_data["self"],
                valid_data["ped"],
                valid_data["mask"],
                valid_data["neighbor"],
                valid_data["age"],
            )
            valid_loss = edge_state_loss(
                valid_delta, valid_risk, valid_data["target"], updater.risk_delta_threshold
            )
            valid_mae = (valid_delta - valid_data["target"]).abs().mean()
            valid_risk_rate = float((valid_risk > 0.5).float().mean().item())
        record = {
            "epoch": epoch,
            "train_loss": train_loss_sum / train_data["cached"].shape[0],
            "valid_loss": float(valid_loss.item()),
            "valid_delta_mae": float(valid_mae.item()),
            "valid_risk_rate": valid_risk_rate,
        }
        history.append(record)
        if record["valid_loss"] < best_valid:
            best_valid = record["valid_loss"]
            best_state = {key: value.detach().cpu().clone() for key, value in updater.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(json.dumps(record, ensure_ascii=False))

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    updater.load_state_dict(best_state)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    updater.save_checkpoint(
        output,
        epoch=min(range(len(history)), key=lambda index: history[index]["valid_loss"]) + 1,
        metrics={
            "dataset": args.dataset,
            "num_records": int(count),
            "train_records": int(train_data["cached"].shape[0]),
            "valid_records": int(valid_data["cached"].shape[0]),
            "best_valid_loss": best_valid,
            "history": history,
        },
    )
    print(json.dumps({"checkpoint": str(output), "best_valid_loss": best_valid}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gc", "ucy", "eth", "hotel"], default="gc")
    parser.add_argument("--max-batches", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--max-delta-norm", type=float, default=0.5)
    parser.add_argument("--risk-delta-threshold", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out", default="experiments/gc_10/train/edge_interaction_state_updater.pth")
    run(parser.parse_args())