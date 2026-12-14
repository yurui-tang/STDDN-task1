"""Train the edge updater with multi-step cached-state rollouts."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

from edge_interaction_state_update import EdgeInteractionStateUpdater
from st_supervisor import Trainer
from train_edge_interaction_state import gather_neighbor_states
from train_interaction_state import interaction_embedding, move_data


def build_trainer(dataset: str) -> Trainer:
    with open(Path("configs") / f"{dataset}.yaml", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config.update({
        "dataset": dataset,
        "mode": "test",
        "rebuild_dataset": False,
        "refresh_policy": "baseline",
        "exp_name": f"{dataset}_{config['valid_steps']}",
    })
    return Trainer(EasyDict(config))


def collect_rollouts(
    trainer: Trainer,
    max_batches: int,
    max_age: int,
    max_sequences_per_batch: int,
    stride: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    teacher = trainer.model.pre_model.eval()
    device = next(teacher.parameters()).device
    records = []
    for batch_index, batch in enumerate(trainer.finetune_train_loaders[:max_batches]):
        move_data(batch, device)
        with torch.no_grad():
            states = [interaction_embedding(teacher, batch, step).float() for step in range(batch.self_features.shape[1])]
            state_tensor = torch.stack(states, dim=1)
            total_steps = state_tensor.shape[1]
            if total_steps <= max_age + 1:
                move_data(batch, "cpu")
                continue
            anchors = list(range(0, total_steps - max_age - 1, stride))
            if len(anchors) > max_sequences_per_batch:
                perm = torch.randperm(len(anchors), generator=generator)[:max_sequences_per_batch]
                anchors = [anchors[int(index)] for index in perm]
            for anchor in anchors:
                valid = batch.mask_p[:, anchor].bool()
                for age in range(1, max_age + 1):
                    valid = valid & batch.mask_p[:, anchor + age].bool()
                    valid = valid & torch.isfinite(state_tensor[:, anchor + age]).all(dim=-1)
                valid = valid & torch.isfinite(state_tensor[:, anchor]).all(dim=-1)
                locations = torch.nonzero(valid, as_tuple=False)
                if locations.numel() == 0:
                    continue
                b_index = locations[:, 0]
                node_index = locations[:, 1]
                anchor_state = state_tensor[:, anchor][b_index, node_index]
                anchor_indices = batch.near_ped_idx[:, anchor][b_index, node_index]
                anchor_mask = batch.neigh_ped_mask[:, anchor][b_index, node_index].bool()
                neighbor_states = gather_neighbor_states(
                    state_tensor[:, anchor], batch.near_ped_idx[:, anchor]
                )
                neighbor_states = neighbor_states[b_index, node_index]
                self_sequence = []
                ped_sequence = []
                target_sequence = []
                for age in range(1, max_age + 1):
                    current_step = anchor + age
                    current = torch.cat((
                        batch.position[:, current_step],
                        batch.velocity[:, current_step],
                        batch.acceleration[:, current_step],
                    ), dim=-1)
                    current_selected = current[b_index, node_index]
                    safe_index = anchor_indices.clamp_min(0).clamp_max(current.shape[1] - 1)
                    source = current[b_index].gather(
                        1,
                        safe_index.unsqueeze(-1).expand(-1, -1, current.shape[-1]),
                    )
                    ped_features = source - current_selected.unsqueeze(1)
                    ped_features = torch.where(
                        anchor_mask.unsqueeze(-1), ped_features, torch.zeros_like(ped_features)
                    )
                    self_sequence.append(batch.self_features[:, current_step][b_index, node_index])
                    ped_sequence.append(ped_features)
                    target_sequence.append(
                        state_tensor[:, current_step][b_index, node_index]
                    )
                records.append({
                    "cached": anchor_state.cpu(),
                    "self": torch.stack(self_sequence, dim=1).cpu(),
                    "ped": torch.stack(ped_sequence, dim=1).cpu(),
                    "mask": anchor_mask.cpu(),
                    "neighbor": neighbor_states.cpu(),
                    "age": torch.arange(1, max_age + 1, dtype=torch.float32).view(1, max_age, 1).expand(anchor_state.shape[0], -1, -1),
                    "target": torch.stack(target_sequence, dim=1).cpu(),
                })
        move_data(batch, "cpu")
        print(json.dumps({"batch": batch_index, "sequences": sum(item["cached"].shape[0] for item in records)}))
    if not records:
        raise RuntimeError("No rollout sequences collected")
    return {key: torch.cat([item[key] for item in records], dim=0) for key in records[0]}


def rollout_loss(updater, batch, threshold):
    cached = batch["cached"]
    total = cached.new_zeros(())
    delta_losses = []
    risk_losses = []
    for age_index in range(batch["self"].shape[1]):
        updated, _, risk = updater(
            cached,
            batch["self"][:, age_index],
            batch["ped"][:, age_index],
            batch["mask"],
            batch["neighbor"],
            batch["age"][:, age_index],
        )
        target = batch["target"][:, age_index]
        state_loss = torch.nn.functional.smooth_l1_loss(updated, target)
        error = (updated.detach() - target).norm(dim=-1, keepdim=True)
        risk_target = (error > threshold).to(dtype=risk.dtype)
        risk_loss = torch.nn.functional.binary_cross_entropy(risk, risk_target)
        total = total + state_loss + 0.25 * risk_loss
        delta_losses.append(state_loss.detach())
        risk_losses.append(risk_loss.detach())
        cached = updated
    return total / batch["self"].shape[1], torch.stack(delta_losses).mean(), torch.stack(risk_losses).mean()


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    trainer = build_trainer(args.dataset)
    records = collect_rollouts(trainer, args.max_batches, args.max_age, args.max_sequences_per_batch, args.stride, args.seed)
    count = records["cached"].shape[0]
    split = max(1, int(count * 0.8))
    train_data = {key: value[:split] for key, value in records.items()}
    valid_data = {key: value[split:] for key, value in records.items()}
    device = next(trainer.model.parameters()).device
    updater = EdgeInteractionStateUpdater(
        interaction_dim=train_data["cached"].shape[-1],
        self_feature_dim=train_data["self"].shape[-1],
        hidden_dim=args.hidden_dim,
        max_delta_norm=args.max_delta_norm,
        risk_delta_threshold=args.risk_delta_threshold,
    ).to(device)
    optimizer = torch.optim.AdamW(updater.parameters(), lr=args.lr, weight_decay=1e-5)
    best = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        updater.train()
        perm = torch.randperm(train_data["cached"].shape[0], device=device)
        train_sum = 0.0
        for start in range(0, perm.numel(), args.batch_size):
            index = perm[start:start + args.batch_size]
            batch = {key: value[index].to(device) for key, value in train_data.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = rollout_loss(updater, batch, args.risk_delta_threshold)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(updater.parameters(), 5.0)
            optimizer.step()
            train_sum += float(loss.item()) * index.numel()
        updater.eval()
        with torch.no_grad():
            valid_batch = {key: value.to(device) for key, value in valid_data.items()}
            valid_loss, valid_delta, valid_risk = rollout_loss(updater, valid_batch, args.risk_delta_threshold)
        row = {
            "epoch": epoch,
            "train_loss": train_sum / train_data["cached"].shape[0],
            "valid_loss": float(valid_loss.item()),
            "valid_state_loss": float(valid_delta.item()),
            "valid_risk_loss": float(valid_risk.item()),
        }
        history.append(row)
        if row["valid_loss"] < best:
            best = row["valid_loss"]
            best_state = {key: value.detach().cpu().clone() for key, value in updater.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(json.dumps(row, ensure_ascii=False))
    if best_state is None:
        raise RuntimeError("No best rollout checkpoint")
    updater.load_state_dict(best_state)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    updater.save_checkpoint(output, epoch=min(range(len(history)), key=lambda i: history[i]["valid_loss"]) + 1, metrics={
        "dataset": args.dataset,
        "num_sequences": int(count),
        "train_sequences": int(train_data["cached"].shape[0]),
        "valid_sequences": int(valid_data["cached"].shape[0]),
        "max_age": args.max_age,
        "risk_delta_threshold": args.risk_delta_threshold,
        "best_valid_loss": best,
        "history": history,
    })
    print(json.dumps({"checkpoint": str(output), "best_valid_loss": best}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gc", "ucy", "eth", "hotel"], default="gc")
    parser.add_argument("--max-batches", type=int, default=12)
    parser.add_argument("--max-age", type=int, default=4)
    parser.add_argument("--max-sequences-per-batch", type=int, default=512)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--max-delta-norm", type=float, default=0.5)
    parser.add_argument("--risk-delta-threshold", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out", default="experiments/gc_10/train/edge_interaction_state_rollout_v6_e025.pth")
    run(parser.parse_args())