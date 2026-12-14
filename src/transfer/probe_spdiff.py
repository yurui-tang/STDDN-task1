"""Execute from a checkout of tsinghua-fib-lab/SPDiff at ee3c9f1, with that checkout in PYTHONPATH."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from data.data import RawData, TimeIndexedPedData
from easydict import EasyDict
from models.autoencoder import AutoEncoder
from spdiff_cache import FactoredSampler


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def get_data(cfg, path):
    r = RawData()
    r.load_trajectory_data(path)
    d = TimeIndexedPedData()
    d.make_dataset(cfg, r)
    for key in (
        "position",
        "velocity",
        "acceleration",
        "obstacles",
        "destination",
        "dest_idx",
        "waypoints",
        "dest_num",
        "mask_p",
    ):
        setattr(d, key, getattr(r, key))
    return d


def context(d, idx, clean=False):
    state = torch.cat((d.position[idx], d.velocity[idx], d.acceleration[idx]), -1)
    ctx = (
        state,
        d.neigh_ped_mask[idx],
        d.self_features[idx],
        d.near_ped_idx[idx],
        d.self_hist_features[idx].nan_to_num(),
        d.obstacles[None].expand(len(idx), -1, -1),
        d.near_obstacle_idx[idx],
        d.neigh_obs_mask[idx],
    )
    return tuple(z.nan_to_num() if z.is_floating_point() and clean else z for z in ctx)


def pilot(model, cfg, path, updates):
    d = get_data(cfg, path)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    losses = []
    for i in range(updates):
        idx = torch.randint(25, d.num_frames - 2, (4,), device="cuda")
        ctx = context(d, idx, True)
        target = d.acceleration[idx + 1]
        ok = d.mask_a_pred[idx].bool() & target.isfinite().all(-1)
        out = model.diffusion.denoise_fn(target.nan_to_num(), curr=ctx[0], context=ctx)
        loss = (out[ok] - target[ok]).square().mean()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0, error_if_nonfinite=True
        )
        opt.step()
        losses.append(float(loss))
    return losses


def compare(x, y, mask):
    same = torch.isfinite(x) == torch.isfinite(y)
    good = torch.isfinite(x) & torch.isfinite(y)
    diff = (x - y).abs().masked_fill(~good, 0)
    return dict(
        max_abs=float(diff.max()),
        finite_diff=int((~same).sum()),
        compared=int((good.all(-1) & mask).sum()),
        valid_max=float(diff[mask].max()),
    )


def main(a):
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(777)
    np.random.seed(777)
    torch.set_num_threads(4)
    cfg = EasyDict(yaml.safe_load(Path("configs/" + a.dataset + ".yaml").read_text()))
    cfg.device = "cuda"
    paths = yaml.safe_load(Path(cfg.data_config).read_text())
    model = AutoEncoder(cfg).cuda()
    report = dict(
        args=vars(a),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        steps=cfg.diffusion_steps,
        seed=777,
        denoiser=cfg.diffnet,
        files={
            s: sha(s)
            for s in [
                "data/data.py",
                f"configs/{a.dataset}.yaml",
                "models/autoencoder.py",
                "models/egnn.py",
                "models/diffusion.py",
                "spdiff_cache.py",
                "probe_spdiff.py",
                paths["train"][0],
                paths["valid"][0],
            ]
        },
    )
    weight = Path(f"{a.dataset}_pilot{a.updates}.pt")
    if a.updates:
        if not weight.exists():
            losses = pilot(model, cfg, paths["train"][0], a.updates)
            torch.save({"state": model.state_dict(), "loss": losses}, weight)
        data = torch.load(weight, map_location="cuda", weights_only=True)
        model.load_state_dict(data["state"])
        report["train_loss"] = data["loss"]
        report["checkpoint"] = sha(weight)
    d = get_data(cfg, paths["valid"][0])
    model.eval()
    orig = model.diffusion.sample
    report["shape"] = list(d.position.shape)
    cases = []
    for f in torch.linspace(25, d.num_frames - 3, a.frames).long().tolist():
        c = context(d, [f])
        cases.append((f, c, torch.isfinite(c[0][0, :, :2]).all(-1)))
    samples = []
    reference = {}
    with torch.no_grad():
        for r in range(-1, a.rounds):
            names = a.methods
            off = (r + a.offset) % len(names)
            for mode in names[off:] + names[:off]:
                fun = (
                    orig
                    if mode == "original"
                    else FactoredSampler(model.diffusion, mode)
                )
                for f, c, valid in cases:
                    torch.manual_seed(777 + f)
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    y = fun(context=c, curr=c[0])
                    torch.cuda.synchronize()
                    wall = time.perf_counter() - begin
                    if mode == "original":
                        if f in reference:
                            torch.testing.assert_close(
                                y, reference[f], rtol=0, atol=0, equal_nan=True
                            )
                        reference[f] = y.clone()
                    if r >= 0:
                        check = compare(reference[f], y, valid)
                        assert (
                            check["compared"]
                            and check["finite_diff"] == 0
                            and check["valid_max"] < 1e-4
                        ), check
                        samples.append(
                            dict(
                                method=mode,
                                round=r,
                                frame=f,
                                seconds=wall,
                                active=int(valid.sum()),
                                **check,
                            )
                        )
                print("STEP", r, mode, wall, flush=True)
    report["samples"] = samples
    out.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["gc", "ucy"], required=True)
    p.add_argument("--updates", type=int, default=150)
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument(
        "--methods", nargs="+", default=["original", "history", "serial", "batched"]
    )
    p.add_argument("--out", required=True)
    main(p.parse_args())
