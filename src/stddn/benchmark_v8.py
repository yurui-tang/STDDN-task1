"""Matched closed-loop comparisons; full is same fast implementation at period one."""

import argparse
import json
from pathlib import Path
import torch
from benchmark_clock_v6 import load, run, setup, metadata, sha
from benchmark_state_v7 import score, digest, verify_injected
from benchmark_depth_v5 import RISK, fresh_batch
from models.st_model import _new_pedestrian_flags, _observation_flags
from interventions_v8 import load_clip
from transport_v8 import restore


def settings(trainer, dataset, name, proxy):
    p = RISK["datasets"][dataset]["max_cache_age"]
    config = setup(trainer, dataset, "fixed", "window", p)
    config.proxy = proxy
    config.transport_mode = None
    config.cache_center = "off"
    if name in (
        "full",
        "old",
        "dense",
        "dense_old",
        "budget",
        "approach",
        "paper",
        "baseline",
    ):
        return setup(trainer, dataset, name, "window", p)
    if name == "filtered":
        config.clock_mode = "forced"
        config.forced_ticks = trainer.start_grid
    if name.startswith("phase"):
        config.phase = int(name[5:])
    if name.startswith("dual"):
        config.history_stride = int(name[4:].split("_")[0])
    if name.endswith("_half") or name == "half":
        config.clock_period = p // 2
    if name.endswith("_quad") or name == "quarter":
        config.clock_period = p // 4
    if name.endswith("_double"):
        config.clock_period = p * 2
    if name == "center":
        config.cache_center = "history"
    if name.startswith("delta"):
        config.transport_mode = "delta"
    if name.startswith("plain"):
        config.transport_mode = "plain"
    if name == "identity":
        config.transport_mode = "delta"
        config.clock_period = 1
    return config


def near_metrics(scene, start, refs, values):
    valid = scene.mask_p_pred.bool().clone()
    valid[: start + 1] = False
    y = scene.labels[..., :2]
    common = valid.clone()
    for p, _ in refs.values():
        common &= torch.isfinite(p).all(-1)
    n = int(common.sum())
    full = refs["full"][0]
    for k, (p, _) in refs.items():
        v = values[k]
        v["matched_n"] = n
        v["matched_mae"] = float((p - y).norm(dim=-1)[common].mean())
        v["matched_drift"] = float((p - full).norm(dim=-1)[common].mean())
        v.update(fp=0, fn=0, tp=0)
    for t in range(start + 1, len(valid), 64):
        mask = common[t : t + 64]
        pair = torch.triu(mask[:, :, None] & mask[:, None, :], 1)

        def close(q):
            z = q[t : t + 64]
            return ((z[:, :, None] - z[:, None, :]).square().sum(-1) < 0.25) & pair

        truth = close(y)
        for k, (p, _) in refs.items():
            pred = close(p)
            values[k]["tp"] += int((truth & pred).sum())
            values[k]["fp"] += int((~truth & pred).sum())
            values[k]["fn"] += int((truth & ~pred).sum())


@torch.no_grad()
def experiment(trainer, scene, start, clip, args):
    out = Path(args.output) / f"{args.dataset}_{clip}_{args.seed}_{args.rep}.json"
    if out.exists():
        raise FileExistsError(out)
    weight = f"records/{args.dataset}_{args.seed}.pt"
    proxy = restore(weight)
    meta = metadata(trainer, scene, start, args)
    meta.update(
        digest=digest(scene),
        dt=scene.time_unit,
        clip=clip,
        proxy=sha(weight),
        protocol="window",
    )
    for f in (
        "transport_v8.py",
        "interventions_v8.py",
        "benchmark_v8.py",
        "benchmark_state_v7.py",
    ):
        meta["source"][f] = sha(f)
    period = RISK["datasets"][args.dataset]["max_cache_age"]
    trainer.start_grid = [start] + [
        q for q in range(start + 8, len(scene.position)) if q % period == 0
    ]
    data = fresh_batch(trainer, scene)
    cfg = settings(trainer, args.dataset, "fixed", proxy)
    inj = _observation_flags(data, cfg, _new_pedestrian_flags(data))[0].bool()
    inj[: start + 1] = False
    refs = {}
    paths = {}
    samples = []
    methods = args.methods
    assert "full" in methods and len(set(methods)) == len(methods)
    for r in range(-1, args.rounds):
        shift = (r * 3 + args.rep * 5) % len(methods)
        order = methods[shift:] + methods[:shift]
        if (r + args.rep) % 2:
            order = order[::-1]
        for method in order:
            cfg = settings(trainer, args.dataset, method, proxy)
            with torch.inference_mode():
                traj, st, elapsed, arrays = run(trainer, scene, start)
            verify_injected(scene, arrays, inj)
            path = dict(
                graph=st.get("spatial_frames", []), history=st.get("history_frames", [])
            )
            if method not in refs:
                refs[method] = (traj.position.clone(), traj.mask_p.clone())
                paths[method] = path
            else:
                assert paths[method] == path
                for x, y in zip(refs[method], (traj.position, traj.mask_p)):
                    torch.testing.assert_close(x, y, rtol=0, atol=0, equal_nan=True)
            samples.append(
                dict(
                    method=method,
                    round=r,
                    seconds=elapsed,
                    g=st.get("model_calls"),
                    h=st.get("history_calls"),
                )
            )
            print(
                "RUN",
                clip,
                r,
                method,
                round(elapsed, 4),
                len(path["graph"]),
                flush=True,
            )
    if "identity" in refs:
        torch.testing.assert_close(
            refs["identity"][0], refs["full"][0], rtol=0, atol=0, equal_nan=True
        )
    values = score(scene, start, refs)
    near_metrics(scene, start, refs, values)
    for k, v in values.items():
        print(
            "RESULT",
            clip,
            k,
            *[round(100 * v[z], 4) for z in ("drift", "mae", "fde", "coverage")],
            v["fp"],
            v["fn"],
            flush=True,
        )
    with out.open("x") as f:
        json.dump(
            dict(meta=meta, paths=paths, samples=samples, metrics=values),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("output")
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--seed", type=int, default=830)
    p.add_argument("--clips", type=int, nargs="+", default=[0])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument(
        "--methods",
        nargs="+",
        default="full old fixed half dual4 center delta plain delta_double".split(),
    )
    a = p.parse_args()
    trainer, original, initial = load(a.dataset)
    for i in a.clips:
        scene, start = load_clip(trainer, a.dataset, i) if i else (original, initial)
        experiment(trainer, scene, start, i, a)
        del scene
