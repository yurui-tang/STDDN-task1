"""V18 paired measurement, no changes to V17. Run from src/stddn."""

import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from benchmark_clock_v6 import load, setup, metadata, sha
from benchmark_state_v7 import score, digest, verify_injected
from benchmark_topology import execute
from benchmark_depth_v5 import fresh_batch
from models.st_model import _observation_flags, _new_pedestrian_flags
from utils.utils import post_process
from topology_v9 import rollout
from factors_v18 import prepare, from_file, history_code
from obstacle_v15 import Both
from transport_v8 import restore
from exact_history_v12 import ExactHistory


class AdvanceClock:
    """Move only the middle call in a 16-frame block; no future states/labels."""

    measure = False

    def __init__(self, end):
        self.end = end
        self.moved = []
        self.checked = []

    def due(self, t, start):
        if t == start or t % 16 == 0:
            return True
        if t % 16 == 4 and t - 4 >= start and t + 4 < self.end:
            change = (self.v - self.anchor).square().sum(-1)
            live = torch.isfinite(self.p[..., 0]) & self.present
            # Observable change in velocity > 0.5 m/s for >= 10% of linked people.
            move = bool(((change > 0.25) & live).sum() * 10 >= live.sum().clamp_min(1))
            self.checked.append(t)
            if move:
                self.moved.append(t)
            return move
        return t % 16 == 8 and (not self.moved or self.moved[-1] != t - 4)

    def commit(self, t, dt):
        pass


class Factor(Both):
    def __init__(self, net, cfg, p, obs, mode):
        super().__init__(net, cfg, p, obs, mode)
        self.kind = cfg.kind18
        self.clock = cfg.clock18
        self.held = None
        if self.clock is not None:
            self.clock.anchor = torch.zeros_like(p)
            self.clock.present = torch.zeros_like(p[..., 0], dtype=torch.bool)

    def advance(self, history, p, v, a, refresh):
        k = self.kind
        if self.clock is not None:
            self.clock.p = p
            self.clock.v = v
            if refresh:
                self.clock.anchor.copy_(v)
                self.clock.present.copy_(p[..., 0].isfinite())
        held = k in ("block", "history")
        if not held or refresh:
            y = [self.spatial(p, v, a, i) for i in range(len(self.tables))]
            if held:
                if self.held is None:
                    self.held = [torch.empty_like(t) for t in y]
                for out, x in zip(self.held, y):
                    out.copy_(x)
        if held:
            y = self.held
        if k in ("block", "space"):
            if refresh:
                self.base.copy_(history_code(self.net, history))
            h = self.base
        elif k == "direct":
            h = (
                history_code(self.net, history)
                if refresh
                else self.proxy(history.flatten(-2))
            )
        elif k == "solo":
            h = self.proxy(history.flatten(-2))
        else:
            estimate = self.proxy(history.flatten(-2))
            if refresh:
                h = history_code(self.net, history)
                self.base.copy_(h - estimate)
                if k == "valid":
                    self.base.masked_fill_(~torch.isfinite(p[..., :1]), 0)
            else:
                h = estimate + self.base
        return torch.cat(([h] + y if self.first else y + [h]), -1)


def run_method(tr, scene, start, m, models):
    cfg = tr.model.config
    net = tr.model.pre_model
    if m in ("live", "features_8", "old"):
        out, st, sec, arr = execute(tr, scene, start, m, 8)
        ticks = st.get(
            "history_frames", st.get("refresh_frames", st.get("neighbor_updates"))
        )
        if m == "live":
            ticks = list(range(start, len(scene.position)))
        return out, arr, sec, ticks, ticks, []
    name = m.split("-")[0]
    kind = m.split("-")[1] if "-" in m else "delta"
    period = int(m.split("-")[2]) if m.count("-") == 2 else 8
    cfg.kind18 = kind
    clock = AdvanceClock(len(scene.position)) if kind == "move" else None
    cfg.clock18 = clock
    cfg.spatial_cls = Both if kind in ("delta", "exact") else Factor
    cfg.direct_lstm = kind == "exact"
    cfg.proxy = ExactHistory(net) if cfg.direct_lstm else models[name]
    try:
        if not clock:
            out, st, sec, arr = execute(
                tr, scene, start, "retain_" + str(period), period
            )
        else:
            setup(tr, cfg.dataset, "fixed", tr.injection, period)
            data = fresh_batch(tr, scene)
            stream = torch.cuda.Stream()
            torch.cuda.synchronize()
            begin = time.perf_counter()
            with torch.cuda.stream(stream):
                out, _, _ = rollout(
                    tr.model, data, start, "retain", period, policy=clock
                )
            torch.cuda.synchronize()
            sec = time.perf_counter() - begin
            st = tr.model.last_refresh_stats
            arr = dict(pos=out.position, vel=out.velocity, acc=out.acceleration)
    finally:
        if cfg.direct_lstm:
            cfg.proxy.close()
    allsteps = list(range(start, len(scene.position)))
    ticks = [] if kind == "solo" else st["history_frames"]
    spatial = ticks if kind in ("block", "history") else allsteps
    standard = [t for t in allsteps if t == start or t % period == 0]
    if clock:
        assert len(ticks) == len(standard) and set(ticks) == (
            set(standard) - {t + 4 for t in clock.moved}
        ) | set(clock.moved)
    elif kind not in ("solo", "exact"):
        assert ticks == standard
    return out, arr, sec, ticks, spatial, (clock.checked if clock else [])


BASE = "live features_8 base-block base-space base-history base-direct base base-exact feature force impulse impulse-direct impulse-solo impulse-move impulse-delta-16".split()


@torch.inference_mode()
def bench(args):
    args.dataset = args.d
    tr, scene, start = load(args.d)
    root = Path(args.root)
    tr.injection = args.protocol
    cfg, net = prepare(tr)
    methods = args.methods or BASE
    names = set(m.split("-")[0] for m in methods) - {"live", "old", "features_8", "hold", "fused"}
    weights = {
        key: str(
            f"records/{args.d}_830.pt"
            if key == "base"
            else root / "weights" / f"{args.d}_{key}_{args.seed}.pt"
        )
        for key in names
    }
    models = {key: restore(path) for key, path in weights.items()}
    for item in args.external or [None]:
        if item:
            scene, start = from_file(tr, root / "external" / (item + ".npy"))
        name = item or args.d
        dest = root / args.phase / (name + "_" + str(args.rep) + ".json")
        dest.parent.mkdir(exist_ok=True)
        assert (
            not dest.exists()
            and "live" in methods
            and len(set(methods)) == len(methods)
        )
        meta = metadata(tr, scene, start, args)
        meta.update(
            student={k: sha(v) for k, v in weights.items()},
            digest=digest(scene),
            record=name,
            dt=scene.time_unit,
        )
        for f in [
            "bench_v18.py",
            "factors_v18.py",
            "transport_v8.py",
            "topology_v9.py",
            "benchmark_topology.py",
            "obstacle_v15.py",
            "obstacle_v15.cu",
            "repair_v15.py",
            "repair_v15.cu",
        ]:
            meta["source"][f] = sha(f)
        data = fresh_batch(tr, scene)
        cfg.observation_mode = args.protocol
        inj = (
            _observation_flags(data, cfg, _new_pedestrian_flags(data))[0].bool().clone()
        )
        inj[: start + 1] = False
        valid = scene.mask_p_pred.bool().clone()
        valid[: start + 1] = False
        assert valid.any() and not (inj & valid).any()
        refs = {}
        paths = {}
        timing = []
        for r in range(-1, args.rounds):
            # Alternate direction and rotate across independent processes.
            order = methods if (args.rep + r) % 2 == 0 else methods[::-1]
            i = (args.rep * 3 + 1 + r) % len(methods)
            for rank, k in enumerate(order[i:] + order[:i]):
                out, arr, sec, ticks, space, checks = run_method(
                    tr, scene, start, k, models
                )
                verify_injected(scene, arr, inj)
                assert digest(scene) == meta["digest"]
                pos = out.position.clone()
                mask = out.mask_p.bool().clone()
                assert torch.isfinite(pos[mask & valid]).all() and ticks is not None
                path = dict(history=ticks, space=len(space), checks=checks)
                if r == -1:
                    refs[k] = (pos, mask)
                    paths[k] = path
                else:
                    assert path == paths[k] and torch.equal(mask, refs[k][1])
                    torch.testing.assert_close(
                        pos, refs[k][0], rtol=0, atol=0, equal_nan=True
                    )
                timing.append([r, rank, k, sec])
                print("TIME", name, r, k, round(sec, 4), len(ticks), flush=True)
        # score() expects float masks in this version of post_process.
        refs = {k: (p, m.float()) for k, (p, m) in refs.items()}
        refs["full"] = refs["live"]
        metrics = score(scene, start, refs)
        del metrics["full"]
        del refs["full"]
        trace = {
            "valid": valid.cpu().numpy(),
            "injection": inj.cpu().numpy(),
            "label": scene.labels[..., :2].cpu().numpy(),
        }
        for k, (pos, mask) in refs.items():
            dev = (pos - refs["live"][0]).norm(dim=-1)
            pts = dev[valid & dev.isfinite()]
            metrics[k].update(
                p99_mm=float(pts.quantile(0.99) * 1000),
                peak_mm=float(pts.max() * 1000),
                mask_diff=int(((refs["live"][1] != mask) & valid).sum()),
            )
            del metrics[k]["blocks"]
            if args.rep == 0:
                trace[k] = pos.cpu().numpy()
                trace[k + "_filled"] = (
                    post_process(scene, pos.clone(), mask, valid.long()).cpu().numpy()
                )
        if args.rep == 0:
            np.savez_compressed(dest.with_suffix(".npz"), **trace)
        dest.write_text(
            json.dumps(
                dict(meta=meta, paths=paths, samples=timing, metrics=metrics),
                allow_nan=False,
            )
        )
        print(
            "RESULT",
            name,
            {k: round(1000 * v["drift"], 5) for k, v in metrics.items()},
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("d")
    p.add_argument("root")
    p.add_argument("phase")
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--seed", type=int, default=1801)
    p.add_argument("--protocol", default="window", choices=["window", "entry"])
    p.add_argument("--external", nargs="+")
    p.add_argument("--methods", nargs="+")
    torch.set_num_threads(1)
    bench(p.parse_args())
