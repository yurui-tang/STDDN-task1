"""Paired closed-loop SPDiff validation. Both methods use the same pilot weights and generator states."""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import yaml
from easydict import EasyDict
from models.autoencoder import AutoEncoder
from probe_spdiff import compare, get_data, sha
from spdiff_cache import FactoredSampler
from single_frame import heading
from utils.utils import post_process


def snapshot(d, frames):
    result = copy.copy(d)
    for name, x in vars(d).items():
        if torch.is_tensor(x):
            setattr(result, name, x.clone())
    result.num_frames = frames
    return result


@torch.no_grad()
def main(a):
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    cfg = EasyDict(yaml.safe_load(Path("configs/" + a.dataset + ".yaml").read_text()))
    cfg.device = "cuda"
    torch.set_num_threads(4)
    val = yaml.safe_load(Path(cfg.data_config).read_text())["valid"][0]
    weight = f"{a.dataset}_{a.weights}.pt"
    model = AutoEncoder(cfg).cuda()
    model.load_state_dict(
        torch.load(weight, map_location="cuda", weights_only=True)["state"]
    )
    model.eval()
    d = get_data(cfg, val)
    d.time_unit = d.meta_data["time_unit"]
    start = cfg.skip_frames
    original_heading = model.get_heading_direction
    methods = {
        "original": model.diffusion.sample,
        "batched": FactoredSampler(model.diffusion),
    }
    report = dict(
        args=vars(a),
        frames=d.num_frames,
        start=start,
        dtype=str(d.position.dtype),
        shape=list(d.position.shape),
        steps=cfg.diffusion_steps,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        torch=torch.__version__,
        checkpoint=sha(weight),
        files={
            p: sha(p)
            for p in [
                "models/autoencoder.py",
                "models/diffusion.py",
                "models/egnn.py",
                "data/data.py",
                val,
                "spdiff_cache.py",
                "single_frame.py",
                "rollout_spdiff.py",
                "probe_spdiff.py",
                f"configs/{a.dataset}.yaml",
            ]
        },
        samples=[],
    )
    for r in range(-1, a.rounds):
        seed = 777 + r
        arrays = {}

        row = dict(round=r, seed=seed, order=[])
        stop = min(d.num_frames, start + (a.warmup if r < 0 else a.length))
        for method in (
            ["original", "batched"]
            if (r + a.offset) % 2 == 0
            else ["batched", "original"]
        ):
            model.get_heading_direction = (
                heading if a.direct and method == "batched" else original_heading
            )
            model.diffusion.sample = methods[method]
            batch = snapshot(d, stop)
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            pred, _, _ = model.generate_multistep_geo(
                batch, t_start=start, load_model=False
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            peak = torch.cuda.max_memory_allocated()
            row["order"].append(method)
            row[method] = dict(seconds=elapsed, peak_bytes=peak)
            print("ROLLOUT", r, method, elapsed, flush=True)
            if r < 0:
                continue
            mask = d.mask_p_pred[:stop].bool().clone()
            mask[: start + 1] = False
            x = pred.position[:stop]
            valid = pred.mask_p[:stop].bool()
            assert torch.isfinite(x[valid]).all()
            filled = post_process(d, x.clone(), valid, mask)
            err = (filled - d.position[:stop]).norm(dim=-1)
            assert torch.isfinite(err[mask]).all()
            row[method].update(
                mae=float(err[mask].mean()),
                coverage=float(valid[mask].float().mean()),
                scored=int(mask.sum()),
            )
            arrays[method] = (
                x,
                valid,
                filled,
                torch.get_rng_state(),
                torch.cuda.get_rng_state(),
            )
        if r >= 0:
            x, y = arrays["original"], arrays["batched"]
            assert torch.equal(x[3], y[3]) and torch.equal(x[4], y[4])
            row["output"] = compare(x[0], y[0], mask)
            row["mask_diff"] = int((x[1] != y[1]).sum())
            row["mean_position_difference"] = float(
                (x[2] - y[2]).norm(dim=-1)[mask].mean()
            )
            row["speedup"] = row["original"]["seconds"] / row["batched"]["seconds"]
            print("COMPARE", row, flush=True)
        report["samples"].append(row)
        out.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["gc", "ucy"])
    p.add_argument("--out", required=True)
    p.add_argument("--weights", choices=["pilot150", "multi300"], default="pilot150")
    p.add_argument("--direct", action="store_true")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--length", type=int, default=100000)
    p.add_argument("--warmup", type=int, default=6)
    main(p.parse_args())
