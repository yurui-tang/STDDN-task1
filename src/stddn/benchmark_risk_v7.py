"""Pair the archived V5 fast path with history centering, using entry-only injection."""

import argparse
import json
from pathlib import Path
import torch
from benchmark_clock_v6 import load, metadata, run, setup
from benchmark_depth_v5 import RISK, evaluate, fresh_batch, sha
from benchmark_state_v7 import digest, score, verify_injected
from models.st_model import _new_pedestrian_flags


def methods(p, eighths=12):
    return {
        "full": dict(period=1, center="off"),
        "fast": dict(period=p, center="off"),
        "center": dict(period=p, center="history"),
        "long": dict(period=p * eighths // 8, center="off"),
        "long_center": dict(period=p * eighths // 8, center="history"),
    }


def configure(trainer, d, name, rule):
    period = rule["period"]
    cfg = setup(trainer, d, "full" if name == "full" else "old", "entry", period)
    cfg.cache_center = rule["center"]
    if name != "full":
        assert not cfg.fixed_clock and cfg.expiry_shortcut and cfg.clock_mode is None
        for key in (
            "max_cache_age",
            "risk_check_interval",
            "risk_graph_interval",
            "risk_event_interval",
        ):
            setattr(cfg, key, period)
    return cfg


@torch.no_grad()
def main(args):
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    trainer, scene, start = load(args.dataset)
    meta = metadata(trainer, scene, start, args)
    for name in (
        "benchmark_state_v7.py",
        "benchmark_risk_v7.py",
        "interval_v7.py",
        "utils/utils.py",
        "utils/metrics.py",
    ):
        meta["source"][name] = sha(name)
    meta.update(scene_sha=digest(scene), observation="entry", dt=scene.time_unit)
    inject = _new_pedestrian_flags(fresh_batch(trainer, scene))[0].bool()
    inject[: start + 1] = False
    meta["injected"] = int(inject.sum())
    p = RISK["datasets"][args.dataset]["max_cache_age"]
    rules = methods(p, args.eighths)
    paths, samples, refs, legacy = {}, {}, {}, {}
    # The dense reference supplies the target trajectory. Give it a separate
    # warm-up and do not report a speedup from its one timed pass.
    for r in range(-1, 4):
        names = list(rules)[1:]
        i = (args.offset + r) % len(names)
        order = names[i:] + names[:i]
        if r <= 0:
            order.append("full")
        for name in order:
            configure(trainer, args.dataset, name, rules[name])
            with torch.inference_mode():
                tr, stats, elapsed, arrays = run(trainer, scene, start)
            verify_injected(scene, arrays, inject)
            h, g = stats["history_frames"], stats["spatial_frames"]
            assert h == g and g[0] == start
            samples.setdefault(name, []).append(
                dict(round=r, seconds=elapsed, g=len(g))
            )
            if r >= 0:
                if name not in refs:
                    refs[name] = (tr.position.clone(), tr.mask_p.clone())
                    legacy[name] = evaluate(scene, tr)
                    paths[name] = g
                else:
                    assert paths[name] == g
                    for a, b in zip(refs[name], (tr.position, tr.mask_p)):
                        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
            print("RUN", args.dataset, name, r, elapsed, len(g), flush=True)
    result = dict(
        meta=meta,
        period=p,
        methods=rules,
        samples=samples,
        paths=paths,
        legacy=legacy,
        metrics=score(scene, start, refs),
    )
    with out.open("x") as f:
        f.write(json.dumps(result, allow_nan=False) + "\n")
    print("SAVED", out, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--dataset", choices=list(RISK["datasets"]), required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--offset", type=int, default=0)
    a.add_argument("--eighths", type=int, choices=(9, 12), default=12)
    main(a.parse_args())
