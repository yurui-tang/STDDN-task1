"""V15 paired comparisons and end-to-end timing. Reuse the V12 scorer and original rollout."""

from pathlib import Path
import argparse
import json
import time
import torch
import triton
from benchmark_clock_v6 import load, setup, metadata, sha
from benchmark_depth_v5 import fresh_batch
from benchmark_state_v7 import digest, score, verify_injected
from benchmark_topology import execute
from benchmark_v8 import near_metrics
from chart_v12 import compile_tables, LocalGraph
from exact_history_v12 import ExactHistory
from interventions_v8 import load_clip
from models.st_model import _observation_flags, _new_pedestrian_flags
from poly_v14 import CENTER, Polynomial, compile_poly, restrict
from transport_v8 import restore
from controls_v14 import FreeGraph, Extrapolate
from repair_v15 import pack, Repair, OPTIONS


@torch.inference_mode()
def run(args, tr, scene, start, clip):
    dest = Path(args.output) / f"{args.dataset}_{clip}_{args.rep}.json"
    if dest.exists():
        raise FileExistsError(dest)
    tr.injection = args.injection
    cfg = setup(tr, args.dataset, "fixed", args.injection, 12)
    net = tr.model.pre_model
    data = fresh_batch(tr, scene)
    inj = _observation_flags(data, cfg, _new_pedestrian_flags(data))[0].bool()
    inj[: start + 1] = False
    meta = metadata(tr, scene, start, args)
    meta.update(
        clip=clip,
        digest=digest(scene),
        triton=triton.__version__,
        dt=scene.time_unit,
        obstacles=data.obstacles.shape[1],
    )
    for name in (
        "controls_v14",
        "poly_v14",
        "kernel_v14",
        "study_v14",
        "chart_v12",
        "chart_kernel",
        "topology_v9",
        "exact_history_v12",
        "benchmark_topology",
        "benchmark_state_v7",
        "benchmark_v8",
        "transport_v8",
        "response_v11",
        "zara_v12",
        "interventions_v8",
    ):
        meta["source"][name + ".py"] = sha(name + ".py")
    if not args.exact:
        weights = f"records/{args.dataset}_830.pt"
        cfg.proxy = restore(weights)
        meta["student"] = sha(weights)
    torch.cuda.synchronize()
    t = time.perf_counter()
    cfg.charts = compile_tables(net, cfg)
    torch.cuda.synchronize()
    meta["table_s"] = time.perf_counter() - t
    center = torch.tensor(CENTER, device="cuda")
    t = time.perf_counter()
    tab = compile_poly(net.egnn, cfg.topk_ped)
    torch.cuda.synchronize()
    meta["poly_s"] = time.perf_counter() - t
    meta["poly_bytes"] = tab.nbytes
    begin = time.perf_counter()
    cfg.bundle = pack(net.egnn)
    torch.cuda.synchronize()
    meta["pack_s"] = time.perf_counter() - begin
    for f in ["repair_v15.cu", "repair_v15.py", "study_v15.py", "chart_kernel.py"]:
        meta["source"][f] = sha(f)
    from obstacle_v15 import Both, pack_obs

    cfg.obs_bundle = (
        pack_obs(net.egnn_obs) if getattr(net, "has_obstacles", False) else None
    )
    for f in ["both_v15.py", "obstacle_v15.cu", "obstacle_v15.py", "obs_select_v15.py"]:
        meta["source"][f] = sha(f)
    names = args.methods
    calibrated = {}
    if any(k.split("_")[0] in ("fit", "meanfit", "linearfit", "hybrid") for k in names):
        from fit_v14 import calibrate

        for f in ["fit_v14.py", "check_v14.py", "test_poly_v14.py", "check_chart.py"]:
            meta["source"][f] = sha(f)
        if not hasattr(tr, "v14_tables"):
            tr.v14_tables = calibrate(net, cfg, tab)
        calibrated, meta["calibration"] = tr.v14_tables
    assert "live" in names and len(set(names)) == len(names)
    refs, paths, samples = {}, {}, []
    for r in range(-1, args.rounds):
        o = (r + args.rep * 2) % len(names)
        for name in names[o:] + names[:o]:
            key = name.split("_")[0]
            cfg.spatial_cls = LocalGraph
            method = name
            if key in (
                "quad",
                "curvature",
                "spread",
                "variance",
                "diagonal",
                "first",
                "unanchored",
            ):
                cfg.poly = (restrict(tab, key), center, key)
                cfg.spatial_cls = Polynomial
                method = "retain_" + name.split("_")[1]
            hook = (
                args.exact and method != "live" and not method.startswith("features_")
            )
            if key in ("free", "freefirst", "freecurv"):
                cfg.poly = (
                    restrict(tab, "curvature") if key == "freecurv" else tab,
                    center,
                    key,
                )
                cfg.spatial_cls = FreeGraph
                cfg.direct_lstm = args.exact
                method = "retain_" + name.split("_")[1]
            if key in ("both", "wall", "dual"):
                cfg.poly = (
                    tab,
                    center,
                    dict(both="fused", wall="free", dual="guard")[key],
                )
                cfg.spatial_cls = Both
                cfg.direct_lstm = args.exact
                method = "retain_" + name.split("_")[1]
            if key in OPTIONS:
                cfg.poly = (tab, center, key)
                cfg.spatial_cls = Repair
                cfg.direct_lstm = args.exact
                method = "retain_" + name.split("_")[1]
            if key in calibrated:
                cfg.poly = (calibrated[key], center, key)
                cfg.spatial_cls = FreeGraph
                cfg.direct_lstm = args.exact
                method = "retain_" + name.split("_")[1]
            if key in ("secant", "norm"):
                cfg.spatial_cls = Extrapolate
                cfg.control = key
                method = "retain_" + name.split("_")[1]
            if hook:
                cfg.proxy = ExactHistory(net)
            try:
                traj, st, seconds, arrays = execute(tr, scene, start, method, 12)
            finally:
                if hook:
                    cfg.proxy.close()
            verify_injected(scene, arrays, inj)
            path = st.get(
                "neighbor_updates",
                st.get("spatial_frames", st.get("refresh_frames", [])),
            )
            if cfg.spatial_cls in (FreeGraph, Repair, Both):
                assert not path and st["edge_calls"] == 0
                path = st["history_frames"]
            if name in refs:
                assert path == paths[name]
                for a, b in zip(refs[name], (traj.position, traj.mask_p)):
                    torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=True)
            else:
                refs[name] = (traj.position.clone(), traj.mask_p.clone())
                paths[name] = path
            samples.append(
                dict(
                    method=name,
                    round=r,
                    seconds=seconds,
                    calls=st["model_calls"],
                    history=len(path)
                    if not args.exact
                    else scene.position.shape[0] - start,
                )
            )
    refs["full"] = refs["live"]
    vals = score(scene, start, refs)
    near_metrics(scene, start, refs, vals)
    valid = scene.mask_p_pred.bool().clone()
    valid[: start + 1] = False
    for k, (p, m) in refs.items():
        diff = (p - refs["live"][0]).norm(dim=-1)
        d = diff[valid & diff.isfinite()]
        vals[k]["tail_mm"] = (
            torch.quantile(d, d.new_tensor([0.5, 0.95, 0.99, 1.0])) * 1000
        ).tolist()
        vals[k]["mask_diff"] = int((valid & (m.bool() != refs["live"][1].bool())).sum())
    del vals["full"]
    del refs["full"]
    if args.trace:
        import numpy as np

        data = {k: p.cpu().numpy() for k, (p, m) in refs.items()}
        data["valid"] = valid.cpu().numpy()
        data["label"] = scene.labels[..., :2].cpu().numpy()
        np.savez_compressed(dest.with_suffix(".npz"), **data)

    print(
        "DRIFT_MM",
        dest.name,
        {k: round(v["drift"] * 1000, 5) for k, v in vals.items()},
        flush=True,
    )
    with dest.open("x") as f:
        json.dump(
            dict(meta=meta, metrics=vals, paths=paths, samples=samples),
            f,
            allow_nan=False,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("output")
    parser.add_argument(
        "--methods", nargs="+", default="live retain_12 quad_12".split()
    )
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--clips", nargs="+", type=int, default=[0])
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--injection", choices=["entry", "window"], default="window")
    parser.add_argument("--zara")
    parser.add_argument("--trace", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(1)
    tr, valid, initial = load(a.dataset)
    for clip in a.clips:
        if a.zara:
            from zara_v12 import (
                convert,
                RawData,
                TimeIndexedPedData,
                first_active_start,
                HASH,
            )

            n, sec = divmod(clip, 10000)
            a.zara_sha = HASH[n]
            cfg = tr.model.config
            path = Path(a.output) / f"zara{n}_{sec}_{a.rep}.npy"
            convert(Path(a.zara) / f"zara{n}.txt", n, sec, path)
            raw = RawData()
            raw.load_trajectory_data(str(path), cfg.grid_size)
            scene = TimeIndexedPedData()
            scene.make_dataset(cfg, raw)
            scene.set_dataset_info(scene, raw, list(range(len(scene))))
            start = first_active_start(fresh_batch(tr, scene), cfg.skip_frames)
        else:
            scene, start = load_clip(tr, a.dataset, clip) if clip else (valid, initial)
        run(a, tr, scene, start, clip)


if __name__ == "__main__":
    main()
