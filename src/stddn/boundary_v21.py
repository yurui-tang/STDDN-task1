"""Is the cold-start gap caused by missing support across an anchor? See V21_PROTOCOL."""

from pathlib import Path
import argparse, json, sys, shutil, torch
from benchmark_clock_v6 import load, sha
from benchmark_topology import execute
from factors_v18 import Collector, prepare, from_file
from learn_v18 import setup
from learn_v19 import pairs, train
from lift_v20 import export
from transport_v8 import codes
from quotient_v19 import compile_heads, use_heads
import bench_v18 as core


@torch.no_grad()
def collect(root, tr, dataset="eth"):
    dest = root / "late" / "transitions.pt"
    sources = json.loads((root / f"collect/{dataset}.json").read_text())
    if dest.exists():
        note = json.loads(dest.with_suffix(".json").read_text())
        assert note["files"] == sources["files"] and sha(dest) == note["sha"]
        return torch.load(dest, map_location="cuda", weights_only=True)
    cfg, net = prepare(tr)
    tr.injection = "entry"
    cfg.spatial_cls = Collector
    cfg.proxy = None
    windows = []
    masks = []
    stats = []
    for file, signature in sources["files"].items():
        assert sha(file) == signature
        scene, start = from_file(tr, file)
        n = scene.position.size(1)
        length = len(scene.position) - start
        cfg.v18_log = torch.full(
            (length, n, 52 + cfg.context_dim), float("nan"), device="cuda"
        )
        res, _, _, _ = execute(tr, scene, start, "retain_8", 8)
        row = cfg.v18_log
        torch.testing.assert_close(
            row[:, :, :2], res.position[start:], equal_nan=True, rtol=0, atol=0
        )
        seen = row[:, :, :2].isfinite().all(-1)
        t, i = seen.nonzero(as_tuple=True)
        r = t - (t + start) % 8
        ok = (t != r) & (r >= 7)
        t, i, r = t[ok], i[ok], r[ok]
        tid = torch.stack([r, t], 1)
        h = row[tid, i[:, None], 2:50].reshape(-1, 2, 8, 3, 2)
        valid = seen[
            tid[:, :, None] + torch.arange(-7, 1, device=t.device), i[:, None, None]
        ]
        assert h.isfinite().all() and valid[:, 1, -1].all()
        assert torch.equal(
            h[:, :, :, 0][valid],
            row[
                tid[:, :, None] + torch.arange(-7, 1, device=t.device),
                i[:, None, None],
                :2,
            ][valid],
        )
        stats.append(
            dict(
                start=start,
                steps=length,
                total=len(h),
                short=int((~valid[:, 1].all(1)).sum()),
                absent_anchor=int((~valid[:, 0, -1]).sum()),
            )
        )
        windows.append(h)
        masks.append(valid)
        cfg.v18_log = None
        print("Bank", stats[-1], flush=True)
    data = torch.cat(windows), torch.cat(masks)
    torch.save(tuple(x.cpu() for x in data), dest)
    dest.with_suffix(".json").write_text(
        json.dumps(
            dict(
                files=sources["files"],
                teacher=sources["teacher"],
                stats=stats,
                sha=sha(dest),
                source=sha("boundary_v21.py"),
            ),
            indent=2,
        )
    )
    return data


@torch.no_grad()
def replace(net, normal, entry, seed, kind):
    # Replace identical slots of the natural and augmented banks. Preserve off-scene slots.
    hist, valid = entry
    torch.manual_seed(seed + 251)
    ids = (
        (~valid[:, 1].all(1)).nonzero().flatten()
        if kind == "birth"
        else torch.arange(len(hist), device=hist.device)
    )
    n = len(normal[0][0]) // 4
    chosen = ids[torch.randint(len(ids), (n,), device=hist.device)]
    a = hist[chosen]
    m = valid[chosen]
    b = a.clone()
    angle = (2 * torch.rand(n, device=a.device) - 1) * torch.pi
    c, s = angle.cos(), angle.sin()
    rot = torch.stack([c, s, -s, c], 1).view(-1, 2, 2)
    delta = (torch.rand(n, 1, 1, 2, device=a.device) * 2 - 1) * 10
    b[:, :, :, 0] -= a[:, 1, -1, 0][:, None, None]
    b = (b.view(n, -1, 2) @ rot).view_as(a)
    b[:, :, :, 0] += delta
    b = torch.where(m[..., None, None], b, a)
    assert torch.equal(b[~m], a[~m])
    out = []
    for (x, y), h in zip(normal, (a, b)):
        teacher = torch.cat(
            [codes(net, z) for z in h.reshape(-1, 8, 6).split(4096)]
        ).view(n, 2, -1)
        out.append((torch.cat([x[:-n], h.flatten(2)]), torch.cat([y[:-n], teacher])))
    return out, dict(
        population=len(ids),
        sampled=2 * n,
        short=int((~m[:, 1].all(1)).sum()),
        absent=int((~m[:, 0, -1]).sum()),
    )


def fit(root, seed):
    tr, _, _ = load("eth")
    net = tr.model.pre_model.eval().requires_grad_(False)
    entry = collect(root, tr)
    normal = pairs(setup("eth", root, net), net, seed)
    late = root / "late"
    (late / "weights").mkdir(exist_ok=True)
    for kind in ["pool", "birth"]:
        save = late / "weights" / f"eth_{kind}_{seed}.pt"
        if save.with_suffix(".json").exists():
            continue
        aux = late / kind
        for sub in ["collect", "weights"]:
            (aux / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "collect/eth.json", aux / "collect/eth.json")
        banks, info = replace(net, normal, entry, seed, kind)
        if not (aux / "weights" / f"eth_wide_{seed}.json").exists():
            train(aux, "eth", seed, "wide", net, banks)
        src = aux / "weights" / f"eth_lift_{seed}.pt"
        if not src.with_suffix(".json").exists():
            export(net, aux, "eth", seed)
        shutil.copy2(src, save)
        info.update(
            kind=kind,
            seed=seed,
            weight=sha(save),
            source=sha("boundary_v21.py"),
            bank=sha(late / "transitions.pt"),
        )
        save.with_suffix(".json").write_text(json.dumps(info, indent=2))
    shutil.copy2(
        root / "weights" / f"eth_lift_{seed}.pt",
        late / "weights" / f"eth_lift_{seed}.pt",
    )


def assess(root, seed, protocol):
    late = root / "late"
    phase = f"{protocol}{seed}"
    files = [
        k
        for k in json.loads((late / "external/late.json").read_text())
        if not (late / phase / (k + "_0.json")).exists()
    ]
    if not files:
        return
    args = argparse.Namespace(
        d="eth",
        root=str(late),
        phase=phase,
        rep=0,
        seed=seed,
        protocol=protocol,
        external=files,
        methods=["live", "base", "lift", "pool", "birth"],
        rounds=0,
    )
    old, meta = core.run_method, core.metadata
    tables = {}

    def record(*a):
        m = meta(*a)
        for file in [
            "boundary_v21.py",
            "learn_v19.py",
            "lift_v20.py",
            "quotient_v19.py",
        ]:
            m["source"][file] = sha(file)
        return m

    def method(tr, scene, start, k, models):
        if k in ("base", "live"):
            return old(tr, scene, start, k, models)
        net = tr.model.pre_model
        if net not in tables:
            tables[net] = compile_heads(net)
        with use_heads(net, tables[net]):
            return old(tr, scene, start, k, models)

    try:
        core.run_method, core.metadata = method, record
        core.bench(args)
    finally:
        core.run_method, core.metadata = old, meta


if __name__ == "__main__":
    torch.set_num_threads(2)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    task = sys.argv[3]
    if task == "fit":
        fit(root, seed)
    else:
        assess(root, seed, task)
