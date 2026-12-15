"""Probe what the discrete response needs, holding the kernel and LSTM fixed.
Only deterministic rollout errors are studied in this comparison, no timings.
"""
import argparse
import json
from pathlib import Path
import torch
from benchmark_topology import execute
from benchmark_clock_v6 import load, setup, metadata, sha
from benchmark_depth_v5 import fresh_batch
from benchmark_state_v7 import digest, score, verify_injected
from benchmark_v8 import near_metrics
from models.st_model import _observation_flags, _new_pedestrian_flags
from chart_v12 import compile_tables
from exact_history_v12 import ExactHistory


def restrict(table, mode):
    if mode == "retain":
        return table
    w = table.cpu().double()
    x = w.new_tensor([1.2, 0.4, 2.0, 1.2, 0.4, 2.2, 2.0])
    slopes = w[:, 1:]
    intercept = w[:, 0] + (slopes * x[None, :, None]).sum(1)
    k = torch.arange(len(w), dtype=w.dtype)
    k -= k.mean()

    def project(z):
        v = k.view(-1, *([1] * (z.ndim - 1)))
        return z.mean(0) + v * (v * z).sum(0) / k.square().sum()

    if mode in ("affine", "slope"):
        intercept = project(intercept)
    if mode in ("affine", "bias"):
        slopes = slopes.mean(0, keepdim=True).expand_as(slopes)
    if mode == "bilinear":
        intercept = project(intercept)
        slopes = project(slopes)
    if mode == "interaction":
        # Individual state response when isolated, plus an average cost per edge.
        q = torch.arange(len(w), dtype=w.dtype)[:, None, None]
        w = w[:1] + q * ((w - w[:1]) * q).sum(0) / q.square().sum()
        return w.to(table).contiguous()
    out = torch.cat(
        ((intercept - (slopes * x[None, :, None]).sum(1))[:, None], slopes), 1
    )
    return out.to(table).contiguous()


@torch.inference_mode()
def run(a):
    tr, scene, start = load(a.dataset)
    tr.injection = "window"
    cfg = setup(tr, a.dataset, "fixed", "window", 12)
    data = fresh_batch(tr, scene)
    inj = _observation_flags(data, cfg, _new_pedestrian_flags(data))[0].bool()
    inj[: start + 1] = False
    net = tr.model.pre_model
    charts = compile_tables(net, cfg)
    meta = metadata(tr, scene, start, a)
    meta.update(
        digest=digest(scene), history="original LSTM every frame", dt=scene.time_unit
    )
    for f in [
        "structure_v12.py",
        "exact_history_v12.py",
        "chart_v12.py",
        "chart_kernel.py",
        "topology_v9.py",
        "benchmark_topology.py",
        "benchmark_state_v7.py",
        "benchmark_v8.py",
    ]:
        meta["source"][f] = sha(f)
    refs = {}
    for m in ("live", "affine", "bias", "slope", "bilinear", "interaction", "retain"):
        if m != "live":
            cfg.charts = [(restrict(w, m), *params) for w, *params in charts]
            cfg.proxy = ExactHistory(net)
        try:
            traj, st, _, arr = execute(
                tr, scene, start, "live" if m == "live" else "retain_12", 12
            )
        finally:
            if m != "live":
                cfg.proxy.close()
        verify_injected(scene, arr, inj)
        assert st["neighbor_updates"] == [
            t
            for t in range(start, scene.num_frames)
            if t == start or m == "live" or t % 12 == 0
        ]
        refs[m] = (traj.position.clone(), traj.mask_p.clone())
    refs["full"] = refs["live"]
    vals = score(scene, start, refs)
    near_metrics(scene, start, refs, vals)
    print({k: v["drift"] * 100 for k, v in vals.items()})
    with (Path(a.output) / f"{a.dataset}.json").open("x") as f:
        json.dump(dict(meta=meta, metrics=vals), f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("output")
    run(p.parse_args())
