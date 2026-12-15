"""Compare feature, adjacency and candidate reuse against captured and original full references."""

import argparse
from pathlib import Path
import json, time, torch
from benchmark_clock_v6 import setup, load, metadata, sha, run
from benchmark_v8 import near_metrics
from benchmark_depth_v5 import fresh_batch, RISK
from benchmark_state_v7 import score, digest, verify_injected
from interventions_v8 import load_clip
from topology_v9 import rollout
from chart_v12 import MODES, compile_tables
from models.st_model import _observation_flags, _new_pedestrian_flags


def execute(trainer, scene, start, m, p):
    setup(trainer, trainer.model.config.dataset, "fixed", trainer.injection, p)
    if m in ("full", "old", "paper", "baseline"):
        setup(trainer, trainer.model.config.dataset, m, trainer.injection, p)
        traj, st, elapsed, arrays = run(trainer, scene, start)
        return traj, st, elapsed, arrays
    data = fresh_batch(trainer, scene)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    method = m.split("_")[0]
    if (
        method
        in (
            "joint",
            "messages",
            "temporal",
            "features",
            "oracleh",
            "direct",
            "response",
            "zero",
            "cold",
            *MODES,
        )
        and "_" in m
    ):
        p = int(m.split("_")[1])
    k = int(m.split("_")[1]) if m.startswith("candidates_") else 16
    with torch.cuda.stream(stream):
        traj, fg, fi = rollout(trainer.model, data, start, method, p, k)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    return (
        traj,
        trainer.model.last_refresh_stats,
        elapsed,
        dict(
            pos=traj.position,
            vel=traj.velocity,
            acc=traj.acceleration,
            mask=traj.mask_p,
        ),
    )


@torch.inference_mode()
def bench(args, trainer, scene, start, clip):
    out = Path(args.output) / f"{args.dataset}_{clip}_{args.rep}.json"
    if out.exists():
        raise FileExistsError(out)
    meta = metadata(trainer, scene, start, args)
    meta.update(
        clip=clip, digest=digest(scene), protocol=args.injection, dt=scene.time_unit
    )
    for f in (
        "benchmark_topology.py",
        "topology_v9.py",
        "benchmark_v8.py",
        "benchmark_state_v7.py",
        "interventions_v8.py",
    ):
        meta["source"][f] = sha(f)
    period = RISK["datasets"][args.dataset]["max_cache_age"]
    cfg = setup(trainer, args.dataset, "fixed", args.injection, period)
    data = fresh_batch(trainer, scene)
    inj = _observation_flags(data, cfg, _new_pedestrian_flags(data))[0].bool()
    inj[: start + 1] = False
    from transport_v8 import restore

    weights = f"records/{args.dataset}_{args.student}.pt"
    trainer.model.config.proxy = restore(weights)
    meta["weights"] = sha(weights)
    for name in ["message_v10.py", "transport_v8.py", "response_v11.py"]:
        meta["source"][name] = sha(name)
    if any(m.split("_")[0] in MODES for m in args.methods):
        for file in ["chart_v12.py", "chart_kernel.py"]:
            meta["source"][file] = sha(file)
        torch.cuda.synchronize()
        begun = time.perf_counter()
        cfg.charts = compile_tables(trainer.model.pre_model, cfg)
        torch.cuda.synchronize()
        meta["table_seconds"] = time.perf_counter() - begun
        meta["table_bytes"] = sum(4 * c[0].numel() for c in cfg.charts)
        meta["obstacles"] = data.obstacles.shape[1]
    refs = {}
    samples = []
    paths = {}
    first = {}
    names = args.methods
    trainer.injection = args.injection
    assert "live" in names and len(set(names)) == len(names)

    def hooks():
        return sum(len(m._forward_pre_hooks) for m in trainer.model.modules())

    baseline_hooks = hooks()
    for r in range(-1, args.rounds):
        shift = (r + args.rep * 2) % len(names)
        order = names[shift:] + names[:shift]
        for m in order:
            traj, stats, secs, arrays = execute(trainer, scene, start, m, period)
            assert hooks() == baseline_hooks
            verify_injected(scene, arrays, inj)
            path = stats.get(
                "neighbor_updates",
                stats.get("spatial_frames", stats.get("refresh_frames", [])),
            )
            print(
                "RUN",
                clip,
                r,
                m,
                round(secs, 5),
                stats["model_calls"],
                len(path),
                flush=True,
            )
            samples.append(
                dict(
                    method=m,
                    round=r,
                    seconds=secs,
                    calls=stats["model_calls"],
                    neighbors=len(path),
                    work={
                        k: stats[k]
                        for k in (
                            "moment_calls",
                            "history_calls",
                            "edge_calls",
                            "receiver_calls",
                            "proxy_calls",
                        )
                        if k in stats
                    },
                )
            )
            if m not in refs:
                refs[m] = (traj.position.clone(), traj.mask_p.clone())
                paths[m] = path
                if m in ("live", "full"):
                    first[m] = arrays
            else:
                assert path == paths[m]
                for x, y in zip(refs[m], (traj.position, traj.mask_p)):
                    torch.testing.assert_close(x, y, atol=0, rtol=0, equal_nan=True)
    if len(first) == 2:
        checks = {}
        for k in ("pos", "vel", "acc", "mask"):
            x, y = [first[z][k] for z in ("full", "live")]
            checks[k] = dict(
                mismatch=int((x.isfinite() != y.isfinite()).sum()),
                max_abs=float((x - y).abs().nan_to_num().max()),
            )
        for k in ("pos", "mask"):
            torch.testing.assert_close(
                first["full"][k], first["live"][k], rtol=0, atol=0, equal_nan=True
            )
        for k in ("vel", "acc"):
            a, b = [first[z][k] for z in ("full", "live")]
            keep = first["full"]["mask"].bool()
            torch.testing.assert_close(a[keep], b[keep], rtol=0, atol=0, equal_nan=True)
        print("CHECK", checks, flush=True)
        meta["equivalence"] = checks
    if "full" not in refs:
        refs["full"] = refs["live"]
        meta["reference"] = "live"
    vals = score(scene, start, refs)
    near_metrics(scene, start, refs, vals)
    for k, v in vals.items():
        print(
            "RESULT",
            clip,
            k,
            *[round(100 * v[z], 5) for z in ("drift", "mae", "fde", "coverage")],
            v["fp"],
            v["fn"],
            flush=True,
        )
    with out.open("x") as f:
        json.dump(
            dict(meta=meta, paths=paths, samples=samples, metrics=vals),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("output")
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--student", type=int, default=830)
    parser.add_argument("--injection", default="window", choices=["window", "entry"])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--clips", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--methods",
        nargs="+",
        default="full live features frozen candidates_12 candidates_24".split(),
    )
    a = parser.parse_args()
    trainer, valid, initial = load(a.dataset)
    for clip in a.clips:
        scene, start = load_clip(trainer, a.dataset, clip) if clip else (valid, initial)
        bench(a, trainer, scene, start, clip)
        del scene
