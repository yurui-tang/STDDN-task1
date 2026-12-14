"""Short, reproducible continuation using upstream SPDiff's multi-frame objective."""

import argparse
import copy
import time
from single_frame import heading
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from data.data import ChanneledTimeIndexedPedData
from easydict import EasyDict
from models.autoencoder import AutoEncoder
from probe_spdiff import get_data, sha


def batch(d, size, length):
    # Advanced indexing isolates all in-place label/history writes by the upstream loss.
    starts = torch.randint(0, d.num_frames - length + 1, (size, 1), device="cuda")
    indices = starts + torch.arange(length, device="cuda")
    b = ChanneledTimeIndexedPedData()
    for field in (
        "position velocity acceleration mask_p mask_p_pred mask_a_pred labels destination dest_idx "
        "self_features self_hist_features ped_features obs_features near_ped_idx neigh_ped_mask "
        "near_obstacle_idx neigh_obs_mask"
    ).split():
        setattr(b, field, getattr(d, field)[indices])
    b.waypoints = d.waypoints.unsqueeze(0).expand(size, -1, -1, -1)
    b.dest_num = d.dest_num
    b.obstacles = d.obstacles
    b.num_frames = length
    b.time_unit = d.meta_data["time_unit"]
    return b


def update(model, opt, b):
    opt.zero_grad(set_to_none=True)
    loss = model.test_multiple_rollouts_for_training_geo(b)
    assert torch.isfinite(loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss


def check_train(model, data, a, cfg):
    # Keep paired optimizer trajectories independent of the actual training run.
    cpu, gpu, src = (
        torch.get_rng_state(),
        torch.cuda.get_rng_state(),
        np.random.get_state(),
    )
    models = {k: copy.deepcopy(model) for k in ("original", "direct")}
    models["direct"].get_heading_direction = heading
    opts = {k: torch.optim.Adam(m.parameters(), lr=a.lr) for k, m in models.items()}
    rows = []
    for i in range(-1, 3):
        d = data[i % len(data)]
        b = batch(d, a.batch, cfg.valid_steps)
        row = dict(round=i, shape=list(b.position.shape), order=[])
        losses = {}
        for k in ["original", "direct"] if i % 2 == 0 else ["direct", "original"]:
            row["order"].append(k)
            example = copy.deepcopy(b)
            torch.manual_seed(1000 + i)
            np.random.seed(1000 + i)
            torch.cuda.synchronize()
            t = time.perf_counter()
            loss = update(models[k], opts[k], example)
            torch.cuda.synchronize()
            row[k] = time.perf_counter() - t
            losses[k] = float(loss)
        assert losses["original"] == losses["direct"]
        row["loss"] = losses["original"]
        grads = 0
        for x, y in zip(models["original"].parameters(), models["direct"].parameters()):
            assert torch.equal(x, y)
            if x.grad is None:
                assert y.grad is None
            else:
                assert torch.equal(x.grad, y.grad)
                grads += 1
        assert grads > 0
        row["matching_gradients"] = grads
        row["matching_parameters"] = len(list(model.parameters()))
        rows.append(row)
        print("PAIRED", row, flush=True)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)
    np.random.set_state(src)
    return rows


def main(a):
    name = a.dataset
    source = f"{name}_pilot150.pt"
    weights = Path(f"{name}_multi{a.updates}.pt")
    out = Path(a.out)
    if weights.exists() or out.exists():
        raise FileExistsError("Choose a new output and checkpoint")
    config = f"configs/{name}.yaml"
    cfg = EasyDict(yaml.safe_load(Path(config).read_text()))
    cfg.device = "cuda"
    torch.manual_seed(777)
    np.random.seed(777)
    torch.set_num_threads(4)
    split = yaml.safe_load(Path(cfg.data_config).read_text())
    assert not set(split["train"]).intersection(split["valid"])
    model = AutoEncoder(cfg).cuda()
    model.load_state_dict(
        torch.load(source, map_location="cuda", weights_only=True)["state"]
    )
    model.train()
    data = [get_data(cfg, p) for p in split["train"]]
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    paired = check_train(model, data, a, cfg)
    model.get_heading_direction = heading
    losses = []
    for i in range(a.updates):
        b = batch(data[i % len(data)], a.batch, cfg.valid_steps)
        loss = update(model, opt, b)
        losses.append(float(loss))
        if i == 0 or (i + 1) % 25 == 0:
            print("TRAIN", name, i + 1, np.mean(losses[-25:]), flush=True)
    torch.save({"state": model.state_dict()}, weights)
    report = dict(
        args=vars(a),
        seed=777,
        source=sha(source),
        checkpoint=sha(weights),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        frames=cfg.valid_steps,
        train=split["train"],
        loss_sum=losses,
        paired=paired,
        files={
            f: sha(f)
            for f in [
                config,
                cfg.data_config,
                "models/autoencoder.py",
                "models/diffusion.py",
                "models/egnn.py",
                "data/data.py",
                "probe_spdiff.py",
                "train_multiframe.py",
                "single_frame.py",
                *split["train"],
            ]
        },
    )
    out.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["gc", "ucy"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--updates", type=int, default=300)
    main(p.parse_args())
