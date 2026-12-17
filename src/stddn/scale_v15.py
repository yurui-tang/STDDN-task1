"""Separate graph search from row evaluation. Static snapshot measurements only."""

import torch
import json
import sys
import statistics
import triton
import math
from pathlib import Path
from benchmark_clock_v6 import load, sha
from chart_v12 import compile_tables
from poly_v14 import CENTER, compile_poly
from repair_v15 import pack, geometry, apply
from obstacle_v15 import pack_obs, evaluate
from topology_v9 import nearest


def original(net, p, v, a, geo):
    ids = geo[1]
    idx = ids.clamp_min(0).long()[None]
    mask = (ids >= 0).float()[None]
    t = p.new_zeros(1, p.shape[1], 3)
    t[..., 2] = 1
    return net.egnn([torch.cat([p, v, a], -1), mask, idx], t, trim_terminal=True)


def fixed(net, p, v, a, params):
    i, m = nearest(p, p, v, 6, 90, params[-1])
    t = p.new_zeros(1, p.shape[1], 3)
    t[..., 2] = 1
    return net.egnn([torch.cat([p, v, a], -1), m, i], t, trim_terminal=True)


def measure(fns, rep, loops):
    # CUDA event samples per graph, after 5 warm-ups. Includes GPU dispatch gaps.
    graphs = {}
    storage = {}
    mem = {}
    samples = {k: [] for k in fns}
    for k, fn in fns.items():
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        mem[k] = torch.cuda.max_memory_allocated() - before
        graphs[k] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[k], stream=torch.cuda.current_stream()):
            storage[k] = fn()
        for _ in range(5):
            graphs[k].replay()
    keys = list(fns)
    for r in range(7):
        o = (r + rep * 2) % len(keys)
        for k in keys[o:] + keys[:o]:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(loops):
                graphs[k].replay()
            b.record()
            b.synchronize()
            samples[k].append(a.elapsed_time(b) * 1e3 / loops)
    return dict(samples_us=samples, peak_bytes=mem, loops=loops)


def case(net, n, pattern, rep, par, poly, bundle):
    rng = torch.Generator().manual_seed(17003 + n + rep * 97)
    # Different coordinates per repetition, shared across routes within a process.
    p = torch.rand(1, n, 2, generator=rng) * (
        math.sqrt(2 * n) if pattern == "fixed_density" else 32
    )
    v = torch.randn(p.shape, generator=rng)
    v = v / v.norm(dim=-1, keepdim=True) * 1.2
    a = torch.randn(p.shape, generator=rng) * 0.25
    if pattern == "stress":
        v[:, ::100] *= 12
        a[:, ::100, 1] = 45
    p, v, a = [t.cuda() for t in [p, v, a]]
    geo = geometry(p, v, a, par)
    ids = geo[1]
    ix, mask = nearest(p, p, v, 6, 90, par[-1])
    different = (
        ix[0].masked_fill(~mask[0].bool(), -1).sort(1).values != ids.sort(1).values
    ).any(-1)

    def method(name, cache=None):
        return apply(p, v, a, par, poly, bundle, name, cache)[0]

    teacher = original(net, p, v, a, geo)
    y, flags = apply(p, v, a, par, poly, bundle, "guard", geo)
    all_y = method("fused", geo)
    cheap = method("free", geo)
    torch.testing.assert_close(all_y, teacher, rtol=2e-5, atol=3e-5)
    torch.testing.assert_close(
        y, torch.where(flags[2][None, :, None].bool(), all_y, cheap), atol=0, rtol=0
    )

    def expand(m):
        return m | ((ids >= 0) & m[ids.long().clamp_min(0)]).any(1)

    m = flags[0].bool()
    r = expand(expand(m))
    need = r.clone()
    j = ids[r]
    need[j[j >= 0].long()] = True
    assert torch.equal(flags[2].bool(), r) and torch.equal(flags[3].bool(), need)
    errors = {}
    for k, pred in [("fused", all_y), ("free", cheap), ("guard", y)]:
        e = (pred - teacher).norm(dim=-1).flatten()
        errors[k] = [float(e.mean()), float(torch.quantile(e, 0.99)), float(e.max())]
    fns = {
        "search": lambda: geometry(p, v, a, par),
        "torch": lambda: fixed(net, p, v, a, par),
        "torch_shared": lambda: original(net, p, v, a, geometry(p, v, a, par)),
    }
    for key in ("free", "guard", "fused"):
        fns[key] = lambda key=key: method(key)
        fns[key + "_rows"] = lambda key=key: method(key, geo)
    return dict(
        n=n,
        pattern=pattern,
        degrees=float(geo[0][:, 0].mean()),
        flags=flags.sum(1).tolist(),
        graph_diff=int(different.sum()),
        errors=errors,
        **measure(fns, rep, 12 if n < 1024 else 4),
    )


def audit(net, scene, par, poly, bundle, tables, dataset, out):
    # Perturb only a second-hop sender. Neither position nor the first-hop means change.
    res = []
    for speed in (1.2, 2.0, 4.0, 8.0, 16.0, 32.0):
        for acc in (0.4, 1.0, 4.0, 16.0, 64.0, 128.0):
            p = torch.tensor(
                [
                    [
                        [0.0, 0.0],
                        [3.0, 0.0],
                        [6.0, 0.0],
                        [20.0, 0.0],
                        [30.0, 0.0],
                        [40.0, 0.0],
                        [50.0, 0.0],
                    ]
                ],
                device="cuda",
            )
            v = torch.zeros_like(p)
            v[..., 0] = 1.2
            v[0, 2, 0] = speed
            a = torch.zeros_like(p)
            a[..., 0] = 0.4
            a[0, 2, 0] = acc
            geo = geometry(p, v, a, par)
            truth = original(net, p, v, a, geo)
            row = dict(speed=speed, acc=acc)
            assert geo[1][0].tolist() == [1, -1, -1, -1, -1, -1] and geo[1][1, 0] == 2
            for name in ["free", "self", "one", "guard", "phys", "fused"]:
                pred, flags = apply(p, v, a, par, poly, bundle, name, geo)
                row[name] = float((pred - truth)[0, 0].norm())
                row[name + "_h"] = pred[0, 0].tolist()
                if flags is not None:
                    row[name + "_rows"] = flags[2].tolist()
            row["truth"] = truth[0, 0].tolist()
            res.append(row)
    stats = []
    for n in (7, 17, 129, 513):
        for ratio in (0.0, 0.03, 0.5, 1.0):
            p = torch.rand(1, n, 2, device="cuda") * 9
            v = torch.randn_like(p)
            a = torch.randn_like(p) * 0.3
            a[0, : int(ratio * n), 0] = 80
            v[0, 1] = 0
            p[0, -1] = float("nan")
            geo = geometry(p, v, a, par)
            truth = original(net, p, v, a, geo)
            pred = apply(p, v, a, par, poly, bundle, "fused", geo)[0]

            def check(x, y):
                torch.testing.assert_close(x[0, :-1], y[0, :-1], rtol=2e-5, atol=4e-5)
                return float((x - y)[0, :-1].abs().max())

            row = dict(n=n, extreme=ratio, ped_max=check(pred, truth))
            if len(tables) > 1:
                ob = torch.rand(1, 101, 2, device="cuda") * 9
                t = p.new_zeros(1, n, 3)
                t[..., 2] = 1
                oi, om = nearest(p, ob, v, 5, 90, tables[1][-1])
                exact = net.egnn_obs(
                    [torch.cat([p, v, a], -1), ob, om, oi], t, trim_terminal=True
                )
                approx = evaluate(p, v, a, ob, tables[1], pack_obs(net.egnn_obs))
                row["obs_max"] = check(approx, exact)
            stats.append(row)
    result = dict(chain=res, parity=stats)
    if dataset == "gc":
        path = out.parent.parent / "diagnosis" / "gc2040.pt"
        x = torch.load(path, map_location="cpu", weights_only=True)["live"]
        points = []
        counts = []
        for t in range(25, 749):
            p, v, a = [x[k][t : t + 1].cuda() for k in ("pos", "vel", "acc")]
            if 468 <= t <= 472:
                for frac in [0.0, 0.01, 0.03, 0.125, 0.25, 0.5, 1.0]:
                    b, c = v.clone(), a.clone()
                    b[0, 68] *= frac
                    c[0, 68] *= frac
                    geo = geometry(p, b, c, par)
                    truth = original(net, p, b, c, geo)
                    row = dict(
                        t=t,
                        fraction=frac,
                        speed=float(b[0, 68].norm()),
                        acc=float(c[0, 68].norm()),
                        ids=geo[1][76].tolist(),
                    )
                    for key in ["free", "one", "guard", "self", "phys", "fused"]:
                        y, flag = apply(p, b, c, par, poly, bundle, key, geo)
                        row[key] = float((y - truth)[0, 76].norm())
                    points.append(row)
            geo = geometry(p, v, a, par)
            f = apply(p, v, a, par, poly, bundle, "free", geo)[0]
            truth = original(net, p, v, a, geo)
            valid = p[0, :, 0].isfinite()
            e = (truth - f)[0].norm(dim=-1)
            big = (e > 0.1) & valid
            row = dict(t=t, n=int(valid.sum()), large=int(big.sum()))
            for key in ["self", "one", "guard", "phys", "half", "twice"]:
                y, flags = apply(p, v, a, par, poly, bundle, key, geo)
                affected = flags[2].bool()
                row[key] = [
                    int(affected.sum()),
                    int((affected & big).sum()),
                    int(flags[3].sum()),
                    float((y - truth)[0, valid].norm(dim=-1).sum()),
                ]
            counts.append(row)
        result.update(points=points, counts=counts)
    return result


@torch.inference_mode()
def main(out, dataset, rep):
    torch.set_num_threads(1)
    torch.manual_seed(14516)
    tr, scene, _ = load(dataset)
    net = tr.model.pre_model
    cfg = tr.model.config
    tables = compile_tables(net, cfg)
    par = tables[0]
    poly = compile_poly(net.egnn, 6), torch.tensor(CENTER, device="cuda")
    bundle = pack(net.egnn)
    torch.cuda.synchronize()
    meta = dict(
        dataset=dataset,
        rep=rep,
        torch=torch.__version__,
        triton=triton.__version__,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        checkpoint=sha(f"experiments/{cfg.exp_name}/train/best_model.pth"),
        source={
            f: sha(f)
            for f in [
                "scale_v15.py",
                "repair_v15.cu",
                "repair_v15.py",
                "obstacle_v15.cu",
                "obstacle_v15.py",
                "obs_select_v15.py",
                "chart_kernel.py",
                "kernel_v14.py",
            ]
        },
    )
    if rep < 0:
        result = audit(net, scene, par, poly, bundle, tables, dataset, out)
    else:
        result = {"cases": []}
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for pattern in ("fixed_density", "fixed_area", "stress"):
                for n in (128, 256, 512, 1024, 2048):
                    r = case(net, n, pattern, rep, par, poly, bundle)
                    result["cases"].append(r)
                    print(
                        dataset,
                        pattern,
                        n,
                        round(statistics.median(r["samples_us"]["guard"]), 2),
                        flush=True,
                    )
    with (out / f"{dataset}_{rep}.json").open("x") as f:
        json.dump(dict(meta=meta, **result), f, allow_nan=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
