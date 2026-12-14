"""Same-model, same-injection closed-loop comparison. Run inside the restored project."""

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from benchmark_depth_v5 import RISK, config_for, delta, evaluate, fresh_batch, sha
from benchmark_refresh import first_active_start
from models.st_model import _new_pedestrian_flags, _observation_flags
from st_supervisor import Trainer
from utils.utils import post_process


def load(dataset):
    cfg = config_for(dataset, "risk")
    trainer = Trainer(cfg)
    model = trainer.model.eval()
    assert len(trainer.finetune_valid_list) == 1 and model.config is cfg
    scene = trainer.finetune_valid_list[0]
    start = first_active_start(trainer.to_batch(copy.copy(scene)), cfg.skip_frames)
    return trainer, scene, start


def setup(trainer, dataset, method, mode, period=None):
    cfg = trainer.model.config
    base = {
        "old": "fast",
        "corrected": "fast",
        "dense_old": "fast",
        "dense": "fast",
        "reference": "risk",
        "reference_dense": "risk",
        "baseline": "baseline",
        "paper": "paper",
    }.get(method, "fixed")
    cfg.update(config_for(dataset, base))
    cfg.observation_mode = mode
    cfg.remember_goal = method in ("corrected", "dense", "reference_dense")
    cfg.clock_mode = None
    cfg.clock_period = period or RISK["datasets"][dataset]["max_cache_age"]
    cfg.phase = 0
    cfg.history_stride = 0
    if "dense" in method:
        cfg.risk_check_interval = max(1, cfg.clock_period // 4)
    if base == "fixed":
        if method in ("approach", "approach_half", "approach_double"):
            cfg.clock_mode = "approach"
            cfg.approach_distance = {
                "approach": 1.0,
                "approach_half": 0.5,
                "approach_double": 2.0,
            }[method]
        elif method in ("graph1", "graph4", "graph8", "budget_graph1"):
            cfg.clock_mode = "budget" if method == "budget_graph1" else "fixed"
            cfg.history_stride = int(method[-1])
        elif method in (
            "fixed_half",
            "fixed_quarter",
            "fixed_three_quarters",
            "fixed_eighth",
        ):
            cfg.clock_mode = "fixed"
            numerator = {
                "fixed_half": 4,
                "fixed_quarter": 2,
                "fixed_three_quarters": 6,
                "fixed_eighth": 1,
            }[method]
            cfg.clock_period = max(1, cfg.clock_period * numerator // 8)
        elif method.startswith("phase"):
            cfg.clock_mode = "fixed"
            cfg.phase = int(method[5:])
        else:
            cfg.clock_mode = method
        if method == "full":
            cfg.clock_mode = "fixed"
            cfg.clock_period = 1
    return cfg


def extras(scene, traj, start, stats):
    raw = traj.position
    valid = scene.mask_p_pred.bool()
    active = scene.mask_p.bool()
    entry = active.clone()
    entry[1:] &= ~active[:-1]
    entry[: start + 1] = False
    t = torch.arange(len(raw), device=raw.device)[:, None]
    since = t - torch.where(entry, t, -1000).cummax(0).values
    early = valid & (since >= 24) & (since < 48)
    filled = post_process(scene, raw.clone(), traj.mask_p, valid.long())
    err = (filled - scene.labels[..., :2]).norm(dim=-1)
    info = dict(
        early_n=int(early.sum()),
        early_mae=float(err[early].mean()) if early.any() else None,
    )
    if "refresh_frames" in stats:
        frames = stats["refresh_frames"]
        hit = torch.zeros(len(raw), 1, dtype=torch.bool, device=raw.device)
        hit[frames] = True
        eligible = valid & (since == 24)
        prev = torch.where(hit, t, -1000).cummax(0).values.roll(1, 0)
        info.update(
            scored_entries=int(eligible.sum()),
            covered=int((eligible & (prev >= t - 17)).sum()),
        )
    return info


def metadata(trainer, scene, start, args):
    cfg = trainer.model.config
    return dict(
        settings=vars(args),
        start=start,
        shape=list(scene.position.shape),
        seed=cfg.seed,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        dtype=str(scene.position.dtype),
        checkpoint=sha(f"experiments/{cfg.exp_name}/train/best_model.pth"),
        source={
            p: sha(p)
            for p in [
                "models/depth.py",
                "models/st_model.py",
                "target_refresh.py",
                "refresh_clock.py",
                "benchmark_clock_v6.py",
                "benchmark_depth_v5.py",
                "benchmark_refresh.py",
                "models/egnn.py",
                "models/diffusion.py",
                "configs/original_risk.json",
                f"configs/{args.dataset}.yaml",
                "data/data.py",
            ]
        },
    )


def run(trainer, scene, start):
    data = fresh_batch(trainer, scene)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    traj, dest, ped = trainer.model.simulate(data, t_start=start)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    stats = copy.deepcopy(getattr(trainer.model, "last_refresh_stats", {}) or {})
    return (
        traj,
        stats,
        elapsed,
        dict(
            pos=traj.position,
            vel=traj.velocity,
            acc=traj.acceleration,
            mask=traj.mask_p,
            dest=dest,
            ped=ped,
        ),
    )


@torch.no_grad()
def main(args):
    trainer, scene, start = load(args.dataset)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    meta = metadata(trainer, scene, start, args)
    data = fresh_batch(trainer, scene)
    entry = _new_pedestrian_flags(data)
    cfg = setup(trainer, args.dataset, "fixed", args.mode)
    injection = _observation_flags(data, cfg, entry)[0].bool()
    injection[: start + 1] = False
    meta.update(
        injected=int(injection.sum()), arrivals=int(entry[:, start + 1 :].sum())
    )
    refs = {}
    samples = []
    for r in range(-args.warmup, args.rounds):
        k = (r + args.offset) % len(args.methods)
        for method in args.methods[k:] + args.methods[:k]:
            cfg = setup(trainer, args.dataset, method, args.mode, args.period)
            with torch.inference_mode():
                traj, stats, elapsed, arrays = run(trainer, scene, start)
            for key in ["pos", "vel", "acc"]:
                original = {
                    "pos": scene.position,
                    "vel": scene.velocity,
                    "acc": scene.acceleration,
                }[key]
                torch.testing.assert_close(
                    arrays[key][injection],
                    original[injection],
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
            row = dict(
                method=method,
                round=r,
                seconds=elapsed,
                calls=stats.get("model_calls"),
                period=cfg.clock_period,
                check_interval=cfg.risk_check_interval,
                remember_goal=cfg.remember_goal,
                observation=cfg.observation_mode,
            )
            for field in (
                "history_calls",
                "refresh_frames",
                "scheduled_frames",
                "approach_decisions",
                "expired_checks",
                "risk_checks",
            ):
                if field in stats:
                    row[field] = stats[field]
            if r >= 0:
                row.update(evaluate(scene, traj), **extras(scene, traj, start, stats))
                if method in refs:
                    for key, v in arrays.items():
                        torch.testing.assert_close(
                            v, refs[method][key], atol=0, rtol=0, equal_nan=True
                        )
                else:
                    refs[method] = {key: v.clone() for key, v in arrays.items()}
            print(
                "RESULT",
                r,
                method,
                elapsed,
                row["calls"],
                row.get("mae"),
                row.get("fde"),
                row.get("collision"),
                row.get("covered"),
                flush=True,
            )
            samples.append(row)
    comparisons = {}
    for a, b in [
        ("old", "reference"),
        ("dense", "reference_dense"),
        ("old", "corrected"),
        ("dense_old", "dense"),
        ("fixed", "old"),
        ("full", "baseline"),
    ]:
        if {a, b} <= refs.keys():
            comparisons[a + "__" + b] = {
                key: delta(val, refs[b][key]) for key, val in refs[a].items()
            }
            print("CHECK", a, b, comparisons[a + "__" + b]["pos"], flush=True)
    if "full" in refs:
        valid = scene.mask_p_pred.bool()

        def complete(a):
            return post_process(scene, a["pos"].clone(), a["mask"], valid.long())

        teacher = complete(refs["full"])
        for m, ref in refs.items():
            diff = (complete(ref) - teacher).norm(dim=-1)
            common = valid & ref["mask"].bool() & refs["full"]["mask"].bool()
            comparisons[m + "__teacher_distance"] = dict(
                mean=float(diff[valid].mean()),
                common_mean=float(diff[common].mean()),
                common_labels=int(common.sum()),
            )
    out.write_text(
        json.dumps(
            dict(meta=meta, samples=samples, comparisons=comparisons), allow_nan=False
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(RISK["datasets"]))
    p.add_argument("--mode", choices=["entry", "window"], default="window")
    p.add_argument(
        "--methods",
        nargs="+",
        default=["fixed", "budget", "balanced", "deadline", "capped"],
    )
    p.add_argument("--period", type=int)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--output", required=True)
    main(p.parse_args())
