"""Stress receiver splitting under both observation conventions on existing checkpoints."""

from pathlib import Path
import argparse, torch, json, copy
from benchmark_topology import execute
from benchmark_clock_v6 import load, sha
from benchmark_depth_v5 import RISK
from transport_v8 import restore
from benchmark_state_v7 import digest


@torch.inference_mode()
def check(d, out):
    tr, scene, start = load(d)
    p = RISK["datasets"][d]["max_cache_age"]
    tr.model.config.proxy = restore(f"records/{d}_830.pt")
    end = scene.num_frames
    active = scene.mask_p.bool()
    entry = active.clone()
    entry[1:] &= ~active[:-1]
    times = torch.arange(end, device=entry.device)[:, None]
    age = times - torch.where(entry, times, -10000).cummax(0).values
    valid = scene.mask_p_pred.bool() & (times > start)
    cut = start + (end - start) // 2
    altered = copy.copy(scene)
    # Replace future observations while retaining start conditions, all masks and metadata.
    for field in [
        "position",
        "velocity",
        "acceleration",
        "self_hist_features",
        "self_features",
    ]:
        val = getattr(scene, field).clone()
        val[cut:] += 13.5
        setattr(altered, field, val)
    report = {
        "data": digest(scene),
        "cut": cut,
        "start": start,
        "source": {
            k: sha(k)
            for k in [
                "diagnose_v11.py",
                "topology_v9.py",
                "message_v10.py",
                "response_v11.py",
            ]
        },
        "modes": {},
    }
    for mode in ("entry", "window"):
        tr.injection = mode

        def sim(m, sc=scene):
            return execute(tr, sc, start, m, p)[-1]

        full = sim("live")
        cur = {}
        for name in ["joint", "response"]:
            original = sim(name)
            modified = sim(name, altered)
            for k in ("pos", "mask", "vel", "acc"):
                torch.testing.assert_close(
                    original[k][:cut], modified[k][:cut], rtol=0, atol=0, equal_nan=True
                )
            changes = int(
                ((original["pos"][cut:] - modified["pos"][cut:]).abs() > 0).sum()
            )
            assert changes > 0
            cur[name] = dict(checked_prefix=cut, changed_suffix=changes)
            exact = sim(name + "_1")
            for k in ("pos", "mask", "vel", "acc"):
                torch.testing.assert_close(
                    full[k], exact[k], rtol=0, atol=0, equal_nan=True
                )
            cur[name]["period_one_equal"] = True
        common = valid.clone()
        positions = {
            k: sim(k)["pos"]
            for k in ("joint", "direct", "oracleh", "features", "response", "zero")
        }
        positions["live"] = full["pos"]
        for z in positions.values():
            common &= torch.isfinite(z).all(-1)
        stats = {}
        for lo, hi in [(0, 25), (25, 49), (49, 97), (97, 1000000)]:
            use = common & (age >= lo) & (age < hi)
            if use.any():
                stats[str(lo)] = dict(
                    n=int(use.sum()),
                    drift_cm={
                        k: float((z - full["pos"]).norm(dim=-1)[use].mean()) * 100
                        for k, z in positions.items()
                    },
                )
        report["modes"][mode] = dict(controls=cur, age_bins=stats)
        print(d, mode, stats, flush=True)
    with out.open("x") as f:
        json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    check(a.dataset, a.out)
