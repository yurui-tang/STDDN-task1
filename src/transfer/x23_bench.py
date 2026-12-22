"""Timed dynamic-roster conditional closed-loop replay. See docs/X23_PROTOCOL.md."""
import argparse, json, random
import numpy as np
import torch
from x23_core import (
    Teacher,
    OUT,
    SPLIT,
    ARCH,
    SEEDS,
    frames,
    init,
    save,
    sha,
    student,
    sync,
    transition,
    advance,
)

MODES = ["hold", "phase", "pool"]
KS = [2, 4, 8]


class Engine:
    def __init__(self, net, fs):
        self.net = net
        self.fs = fs
        self.cache = {}
        self.sizes = sorted(set(len(ids) for ids, x in fs))
        self.student = (
            student(net.features(fs[0][1]).size(1), net.wid)
            .eval()
            .requires_grad_(False)
        )
        self.state = torch.zeros(27, 6, device="cuda")
        self.anchor = self.state.new_zeros(27, net.wid)
        self.last = torch.zeros_like(self.anchor)
        self.obs = torch.zeros_like(self.state)
        self.indices = torch.zeros(27, device="cuda", dtype=torch.long)
        self.trace = self.state.new_zeros(len(fs), 27, 6)
        self.truth = torch.zeros_like(self.trace)
        self.valid = torch.zeros(len(fs), 27, dtype=torch.bool, device="cuda")
        self.transitions = []
        self.walls = {}
        for t, (ids, x) in enumerate(fs):
            n = len(ids)
            assert n > 0
            self.truth[t, :n] = x
            if t + 1 == len(fs):
                break
            prev = fs[t - 1][0] if t else ()
            nxt, obs = fs[t + 1]
            ix = transition(ids, nxt)
            m = len(nxt)
            self.valid[t + 1, :m] = ix < n
            self.transitions.append(
                (
                    n,
                    ids != prev,
                    torch.nn.functional.pad(ix, (0, 27 - m), value=n),
                    self.truth[t + 1],
                    self.trace[t + 1],
                )
            )
        self.events = sum(int(change) for n, change, *_ in self.transitions)

    def step(self, n, op):
        x = self.state[:n]
        net = self.net
        if op == "live":
            z = net.encode(x)
        elif op in ("full", "fresh"):
            z = net.encode(x)
            self.anchor[:n].copy_(z)
            if op == "fresh":
                self.last[:n].copy_(self.student(net.features(x)))
        elif op == "hold":
            z = self.anchor[:n]
        else:
            assert op == "delta"
            z = self.anchor[:n] + (self.student(net.features(x)) - self.last[:n])
        u = net.decode(z, x)
        self.state.copy_(advance(x, u, self.indices, self.obs))

    def capture(self):
        # Graphs see real active N, not 27 queries for empty slots. All arms use same transition.
        for op in ("live", "full", "fresh", "delta", "hold"):
            start = sync()
            for n in self.sizes:
                self.state.zero_()
                self.indices.fill_(n)
                self.obs.zero_()
                for _ in range(3):
                    self.step(n, op)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self.step(n, op)
                self.cache[n, op] = g
            self.walls[op] = sync() - start

    def run(self, mode, k, graph=True):
        self.state.copy_(self.truth[0])
        self.trace[0].copy_(self.state)
        ticks = 0
        calls = 0
        for n, changed, ix, obs, record in self.transitions:
            if changed or ticks >= k or mode == "live":
                op = (
                    "live"
                    if mode == "live"
                    else ("full" if mode == "hold" else "fresh")
                )
                ticks = 0
                calls += 1
            else:
                op = "hold" if mode == "hold" else "delta"
            ticks += 1
            self.indices.copy_(ix)
            self.obs.copy_(obs)
            if graph:
                self.cache[n, op].replay()
            else:
                self.step(n, op)
            record.copy_(self.state)
        return calls

    def load(self, key, mode, seed):
        dst = OUT / f"{key}_{mode}_{seed}.pt"
        record = json.loads(dst.with_suffix(".json").read_text())
        assert sha(dst) == record["weight"]
        old = [p.data_ptr() for p in self.student.parameters()]
        self.student.load_state_dict(
            torch.load(dst, map_location="cuda", weights_only=True)
        )
        assert old == [p.data_ptr() for p in self.student.parameters()]

    def audit(self, mode, k):
        self.run(mode, k, False)
        ref = self.trace.clone()
        self.run(mode, k)
        err = (self.trace - ref).abs().max().item()
        assert err <= 1e-5, (mode, k, err)
        return err

    def score(self, ref):
        y = self.trace[self.valid]
        x = ref[self.valid]
        gt = self.truth[self.valid]
        assert torch.isfinite(y).all() and torch.equal(
            self.trace[~self.valid], self.truth[~self.valid]
        )
        d = torch.linalg.vector_norm(y[:, :2] - x[:, :2], dim=1) * 1000
        video = torch.linalg.vector_norm(y[:, :2] - gt[:, :2], dim=1)
        return dict(
            n=len(d),
            mm=d.mean().item(),
            p95_mm=d.quantile(0.95).item(),
            p99_mm=d.quantile(0.99).item(),
            max_mm=d.max().item(),
            video_m=video.mean().item(),
        )


@torch.inference_mode()
def bench(arch, scene, rep):
    key = f"{arch}_{scene}"
    path = OUT / f"bench_{key}_{rep}.json"
    if path.exists():
        return
    fs, info = frames(scene, False)
    net = Teacher(arch, scene)
    b = Engine(net, fs)
    b.capture()
    meta = dict(
        arch=arch,
        scene=scene,
        rep=rep,
        info=info,
        events=b.events,
        sizes=b.sizes,
        weight=net.digest,
        setup=b.walls,
        code={p: sha(p) for p in ["x23_core.py", "x23_fit.py", "x23_bench.py"]},
        hardware=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        torch=torch.__version__,
        dtype="float32",
    )
    data = []
    quality = []
    audit = {}
    arrays = {}
    base = SEEDS[0]
    b.run("live", 1)
    ref = b.trace.clone()
    if rep == 0:
        arrays["truth"] = b.truth.cpu().numpy()
        arrays["valid"] = b.valid.cpu().numpy()
        arrays["ref"] = ref.cpu().numpy()
        audit["live"] = b.audit("live", 1)
        for m in MODES:
            if m != "hold":
                b.load(key, m, base)
            audit[m] = b.audit(m, 4)
    arms = [("live", 1)] + [(m, k) for m in MODES for k in KS]
    rng = random.Random(6800 + rep)
    for warm in [True, False]:
        rng.shuffle(arms)
        for m, k in arms:
            if m in ("pool", "phase"):
                b.load(key, m, base)
            start = sync()
            calls = b.run(m, k)
            ms = 1000 * (sync() - start)
            data.append(dict(mode=m, k=k, ms=ms, calls=calls, warm=warm, seed=base))
            if not warm:
                score = b.score(ref)
                data[-1].update(score)
                if rep == 0:
                    quality.append(dict(mode=m, k=k, seed=base, **score))
                    arrays[f"{m}_{k}_{base}"] = b.trace.cpu().numpy().copy()
            if m == "live":
                assert torch.equal(ref, b.trace)
    if rep == 0:
        for seed in SEEDS[1:]:
            for m in ["pool", "phase"]:
                b.load(key, m, seed)
                for k in KS:
                    b.run(m, k)
                    score = b.score(ref)
                    quality.append(dict(mode=m, k=k, seed=seed, **score))
                    arrays[f"{m}_{k}_{seed}"] = b.trace.cpu().numpy().copy()
        np.savez_compressed(OUT / f"traces_{key}.npz", **arrays)
    save(path, dict(meta=meta, times=data, quality=quality, audit=audit))
    print(
        key,
        rep,
        [
            (r["mode"], r["k"], round(r["ms"], 2), round(r["mm"], 2))
            for r in data
            if not r["warm"] and r["k"] in (1, 4)
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rep", type=int)
    p.add_argument("--arch", choices=ARCH)
    p.add_argument("--scene", choices=list(SPLIT))
    args = p.parse_args()
    init()
    for a in [args.arch] if args.arch else ARCH:
        for s in [args.scene] if args.scene else SPLIT:
            bench(a, s, args.rep)
