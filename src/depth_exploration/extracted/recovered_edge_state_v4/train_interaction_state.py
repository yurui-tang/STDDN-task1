"""Train a one-step predictor for cached pedestrian interaction states."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

from interaction_state_update import InteractionStateUpdater, gaussian_delta_loss

def move_data(batch, device):
    if hasattr(batch, "to"):
        result = batch.to(device)
        return batch if result is None else result
    for name, value in vars(batch).items():
        if isinstance(value, torch.Tensor):
            setattr(batch, name, value.to(device))
    return batch

from st_supervisor import Trainer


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


def interaction_embedding(model, batch, step: int) -> torch.Tensor:
    batch_size, _, nodes = batch.self_features.shape[:3]
    beta = torch.zeros((batch_size,), dtype=batch.self_features.dtype, device=batch.self_features.device)
    time_emb = torch.zeros(
        (batch_size, nodes, 3),
        dtype=batch.self_features.dtype,
        device=batch.self_features.device,
    )
    time_emb[..., 2] = 1.0
    acceleration = batch.acceleration[:, step]
    position = batch.position[:, step]
    velocity = batch.velocity[:, step]
    current = torch.cat((position, velocity, acceleration), dim=-1)
    near_obstacle_idx = batch.near_obstacle_idx[:, step]
    obstacles = batch.obstacles
    if obstacles.ndim == 2:
        obstacles = obstacles.unsqueeze(0)
    if obstacles.shape[0] == 1 and near_obstacle_idx.shape[0] > 1:
        obstacles = obstacles.expand(near_obstacle_idx.shape[0], -1, -1)
    elif obstacles.shape[0] != near_obstacle_idx.shape[0]:
        raise ValueError(
            f"obstacle batch {obstacles.shape[0]} does not match sample batch "
            f"{near_obstacle_idx.shape[0]}"
        )
    context = (
        current,
        batch.neigh_ped_mask[:, step],
        batch.self_features[:, step],
        batch.near_ped_idx[:, step],
        torch.nan_to_num(batch.self_hist_features[:, step]),
        obstacles,
        near_obstacle_idx,
        batch.neigh_obs_mask[:, step],
    )
    cached = model.encode_cached_context(
        acceleration, beta, context, time_emb=time_emb
    )
    return cached[1] if len(cached) == 4 else cached[0]

def collect_pairs(trainer: Trainer, max_batches: int) -> tuple[list[dict], int, int]:
    teacher = trainer.model.pre_model.eval()
    device = next(teacher.parameters()).device
    records: list[dict] = []
    hidden_dim = 0
    self_dim = 0

    for batch_index, batch in enumerate(trainer.finetune_train_loaders[:max_batches]):
        batch.to(device)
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
                current = current[valid].float().cpu()
                target = (following[valid] - following.new_tensor(0.0)).float().cpu()
                # The target is the change from the current full EGNN state.
                target = (following - interaction_embedding(teacher, batch, step))[valid]
                target = target.float().cpu()
                self_features = batch.self_features[:, step][valid].float().cpu()
                ped_features = batch.ped_features[:, step][valid].float().cpu()
                neigh_mask = batch.neigh_ped_mask[:, step][valid].bool().cpu()
                records.append(
                    {
                        "cached": current,
                        "self": self_features,
                        "ped": ped_features,
                        "mask": neigh_mask,
                        "age": torch.ones((current.shape[0], 1)),
                        "target": target,
                    }
                )
                hidden_dim = current.shape[-1]
                self_dim = self_features.shape[-1]
        batch.to("cpu")
        if batch_index + 1 >= max_batches:
            break

    if not records:
        raise RuntimeError("No valid consecutive interaction states were collected")
    return records, hidden_dim, self_dim


def merge_records(records: list[dict]) -> dict[str, torch.Tensor]:
    keys = records[0].keys()
    return {key: torch.cat([item[key] for item in records], dim=0) for key in keys}


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    trainer = build_trainer(args.dataset)
    records, interaction_dim, self_dim = collect_pairs(trainer, args.max_batches)

    split = max(1, int(len(records) * 0.8))
    train_data = merge_records(records[:split])
    valid_data = merge_records(records[split:] or records[-1:])
    device = next(trainer.model.parameters()).device
    updater = InteractionStateUpdater(
        interaction_dim=interaction_dim,
        self_feature_dim=self_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(updater.parameters(), lr=args.lr, weight_decay=1e-5)

    def move(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: value.to(device) for key, value in data.items()}

    train_data = move(train_data)
    valid_data = move(valid_data)
    train_count = train_data["cached"].shape[0]
    best_valid = float("inf")
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        updater.train()
        permutation = torch.randperm(train_count, device=device)
        train_loss_sum = 0.0
        for start in range(0, train_count, args.batch_size):
            index = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            updated, delta, logvar = updater(
                train_data["cached"][index],
                train_data["self"][index],
                train_data["ped"][index],
                train_data["mask"][index],
                train_data["age"][index],
            )
            loss = gaussian_delta_loss(delta, logvar, train_data["target"][index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(updater.parameters(), 5.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * index.numel()

        updater.eval()
        with torch.no_grad():
            _, valid_delta, valid_logvar = updater(
                valid_data["cached"],
                valid_data["self"],
                valid_data["ped"],
                valid_data["mask"],
                valid_data["age"],
            )
            valid_loss = gaussian_delta_loss(
                valid_delta, valid_logvar, valid_data["target"]
            )
            valid_mae = (valid_delta - valid_data["target"]).abs().mean()
        train_loss = train_loss_sum / train_count
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_loss": float(valid_loss.item()),
                "valid_delta_mae": float(valid_mae.item()),
            }
        )
        if float(valid_loss.item()) < best_valid:
            best_valid = float(valid_loss.item())
            best_state = {key: value.detach().cpu().clone() for key, value in updater.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(json.dumps(history[-1], ensure_ascii=False))

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    updater.load_state_dict(best_state)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    updater.save_checkpoint(
        output,
        optimizer=None,
        epoch=min(range(len(history)), key=lambda i: history[i]["valid_loss"]) + 1,
        metrics={
            "dataset": args.dataset,
            "num_records": int(train_count + valid_data["cached"].shape[0]),
            "train_records": int(train_count),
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
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out", default="experiments/gc_10/train/interaction_state_updater.pth")
    run(parser.parse_args())