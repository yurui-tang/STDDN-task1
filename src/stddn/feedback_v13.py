"""Causal control using the just-finished interval's acceleration defect."""

import argparse
import json
from pathlib import Path
import time
import torch
from benchmark_clock_v6 import load, setup, metadata, sha
from benchmark_topology import execute
from benchmark_depth_v5 import fresh_batch
from benchmark_state_v7 import score, digest, verify_injected
from benchmark_v8 import near_metrics
from chart_v12 import compile_tables
from models.st_model import _observation_flags, _new_pedestrian_flags
from topology_v9 import rollout
from transport_v8 import restore


def choose(err, lag, dt, eps):
    # At H+1 an acceleration predicted on tick j has weight H-1-j.
    # Treat its defect as growing linearly from a zero anchor. This is a model,
    # not a guarantee on the feedback dynamics of the simulator.
    if lag == 0:
        return 12
    choices = [
        h
        for h in (12, 16, 20, 24)
        if dt * dt * h * (h - 1) * (h - 2) * err <= 6 * lag * eps
    ]
    return max(choices, default=12)


class Feedback:
    def __init__(self, like, eps, schedule=None):
        self.eps = eps
        self.scheduled = set(schedule) if schedule is not None else None
        self.measure = self.scheduled is None
        self.events = []
        self.prev = None
        self.value = like.new_zeros(())
        self.next = None

    def due(self, t, start):
        return t == start or (t == self.next if self.measure else t in self.scheduled)

    def observe(self, p, error):
        live = torch.isfinite(p).all(-1)
        norm = error.square().sum(-1).masked_fill(~live, 0.0)
        self.value.copy_((norm.sum() / live.sum().clamp_min(1)).sqrt())

    def commit(self, t, dt):
        if not self.measure:
            return
        value = float(self.value) if self.prev is not None else 0.0
        lag = t - self.prev if self.prev is not None else 0
        h = choose(value, lag, dt, self.eps)
        self.events.append([t, value, h])
        self.prev = t
        self.next = t + h


@torch.inference_mode()
def experiment(dataset, out, rep):
    tr, scene, start = load(dataset)
    tr.injection = "window"
    cfg = setup(tr, dataset, "fixed", "window", 12)
    initial = fresh_batch(tr, scene)
    inj = _observation_flags(initial, cfg, _new_pedestrian_flags(initial))[0].bool()
    inj[: start + 1] = False
    cfg.proxy = restore(f"records/{dataset}_830.pt")
    cfg.charts = compile_tables(tr.model.pre_model, cfg)
    meta = metadata(tr, scene, start, argparse.Namespace(dataset=dataset, rep=rep))
    meta.update(
        digest=digest(scene),
        weights=sha(f"records/{dataset}_830.pt"),
        dt=scene.time_unit,
    )
    for file in [
        "feedback_v13.py",
        "chart_kernel.py",
        "chart_v12.py",
        "benchmark_topology.py",
        "topology_v9.py",
    ]:
        meta["source"][file] = sha(file)

    def one(name):
        if name in ["live", "response_12", "retain_12", "retain_24"]:
            traj, stats, sec, arr = execute(tr, scene, start, name, 12)
            events = []
        else:
            data = fresh_batch(tr, scene)
            stream = torch.cuda.Stream()
            torch.cuda.synchronize()
            tic = time.perf_counter()
            suffix = name.split("_")[1]
            eps = int(suffix) / 1000000
            oracle = None
            if name.startswith("even_"):
                # Post-hoc compute-matched comparator only. Never used by feedback.
                n = len(paths["adaptive_" + suffix])
                size = scene.num_frames - start
                oracle = [start + i * size // n for i in range(n)]
            with torch.cuda.stream(stream):
                policy = Feedback(data.position, eps, oracle)
                traj, _, _ = rollout(tr.model, data, start, "retain", 12, policy=policy)
            torch.cuda.synchronize()
            sec = time.perf_counter() - tic
            stats = tr.model.last_refresh_stats
            arr = dict(
                pos=traj.position,
                vel=traj.velocity,
                acc=traj.acceleration,
                mask=traj.mask_p,
            )
            events = policy.events
        verify_injected(scene, arr, inj)
        return (
            (traj.position.clone(), traj.mask_p.clone()),
            sec,
            stats["neighbor_updates"],
            events,
        )

    order = [
        "live",
        "response_12",
        "retain_12",
        "retain_24",
        "adaptive_500",
        "adaptive_2000",
        "even_500",
        "even_2000",
    ]
    times = {k: [] for k in order}
    refs = {}
    paths = {}
    events = {}
    for r in (-1, 0, 1):
        shift = 0 if r < 0 else (rep * 3 + r) % len(order)
        for key in order[shift:] + order[:shift]:
            xy, seconds, ticks, ev = one(key)
            times[key].append(seconds)
            if r == -1:
                paths[key] = ticks
                events[key] = ev
                refs[key] = xy
            else:
                assert ticks == paths[key] and ev == events[key]
                for x, y in zip(refs[key], xy):
                    torch.testing.assert_close(x, y, atol=0, rtol=0, equal_nan=True)
    refs["full"] = refs["live"]
    metrics = score(scene, start, refs)
    near_metrics(scene, start, refs, metrics)
    for key in order:
        print(key, len(paths[key]), times[key], metrics[key]["drift"] * 100, flush=True)
    with (out / f"{dataset}_{rep}.json").open("x") as f:
        json.dump(
            dict(meta=meta, paths=paths, seconds=times, events=events, metrics=metrics),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("out", type=Path)
    p.add_argument("rep", type=int)
    a = p.parse_args()
    experiment(a.dataset, a.out, a.rep)
