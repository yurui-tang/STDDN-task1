"""Paired interventions. Each trajectory is replayed from an identical prefix, with exogenous observation injection."""
import argparse
import json
from pathlib import Path

import torch
from benchmark_clock_v6 import load, metadata, run, setup, sha
from utils.utils import post_process


def choose(scene, start, clock, limit):
    active = scene.mask_p.bool()
    rises = active.clone()
    rises[1:] &= ~active[:-1]
    ends = len(active)
    choices = []
    for t in range(start + 24, ends - 24):
        if t in clock:
            continue
        nxt = next((q for q in clock if q > t), None)
        if nxt is None:
            continue
        last = max(q for q in clock if q < t)
        walkers = rises[t - 23] & active[t] & scene.mask_p_pred[t + 1].bool()
        if t - last >= 17 and walkers.any():
            choices.append((t, nxt, walkers))
    if len(choices) > limit:
        choices = [
            choices[i]
            for i in torch.linspace(0, len(choices) - 1, limit).round().long().tolist()
        ]
    return choices


def group_masks(state, walkers):
    p = state["pos"]
    v = state["vel"]
    valid = torch.isfinite(p).all(-1)
    assert valid[walkers].all()
    others = valid & ~walkers
    r = p[walkers, None] - p[None, :]
    u = v[walkers, None] - v[None, :]
    dt = (-(r * u).sum(-1) / u.square().sum(-1).clamp_min(1e-8)).clamp(0, 1.92)
    close = (r + dt[..., None] * u).norm(dim=-1)
    near = others & (r.norm(dim=-1) < 4).any(0)
    gap = float(close[:, others].min()) if others.any() else None
    return dict(new=walkers, neighbor=near, all=torch.ones_like(walkers)), gap


def summarize(scene, t, groups, runs):
    out = {}
    labels = scene.labels[..., :2]
    valid = scene.mask_p_pred.bool()
    filled = {
        k: post_process(scene, tr.position.clone(), tr.mask_p, valid.long())
        for k, tr in runs.items()
    }
    for h in (8, 16, 24):
        sl = slice(t + 1, t + 1 + h)
        row = {}
        for k, grp in groups.items():
            idx = valid[sl] & grp
            if not idx.any():
                continue
            common = idx.clone()
            for tr in runs.values():
                common &= torch.isfinite(tr.position[sl]).all(-1)
            d = dict(labels=int(idx.sum()), common=int(common.sum()))
            for variant, f in filled.items():
                err = (f[sl] - labels[sl]).norm(dim=-1)
                distance = (f[sl] - filled["teacher"][sl]).norm(dim=-1)
                d[variant] = dict(
                    mae=float(err[idx].mean()),
                    teacher_distance=float(distance[idx].mean()),
                    common_mae=float(err[common].mean()) if common.any() else None,
                )
            row[k] = d
        # One direction per unordered pair. Include only pairs involving the newly released group.
        contacts = {}
        for key, tr in runs.items():
            pos = tr.position[sl]
            dist = (pos[:, groups["new"], None] - pos[:, None, ~groups["new"]]).norm(
                dim=-1
            )
            contacts[key] = int((dist < 0.5).sum())
        row["new_other_close_pair_frames"] = contacts
        out[str(h)] = row
    return out


@torch.no_grad()
def experiment(args):
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    trainer, scene, start = load(args.dataset)
    meta = metadata(trainer, scene, start, args)
    meta["source"]["intervene_v6.py"] = sha("intervene_v6.py")
    setup(trainer, args.dataset, "fixed", "window")
    with torch.inference_mode():
        base, stats, _, prefix = run(trainer, scene, start)
    clock = stats["scheduled_frames"]
    trials = []
    for t, nxt, walkers in choose(scene, start, clock, args.limit):
        clock_set = set(clock)
        runs = {"fixed": base}
        groups, gap = group_masks({k: prefix[k][t] for k in ("pos", "vel")}, walkers)
        record = dict(
            t=t,
            next_tick=nxt,
            closest_projected_m=gap,
            entrants=int(walkers.sum()),
            neighbors=int(groups["neighbor"].sum()),
            calls={"fixed": stats["model_calls"]},
        )
        for variant, ticks in [
            ("extra", clock_set | {t}),
            ("move", (clock_set - {nxt}) | {t}),
            ("teacher", clock_set | set(range(t, t + 24))),
        ]:
            cfg = setup(trainer, args.dataset, "forced", "window")
            cfg.forced_ticks = sorted(ticks)
            with torch.inference_mode():
                tr, details, _, arrays = run(trainer, scene, start)
            for k in ("pos", "vel", "acc", "mask"):
                torch.testing.assert_close(
                    arrays[k][: t + 1],
                    prefix[k][: t + 1],
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
            assert t in details["refresh_frames"]
            record["calls"][variant] = details["model_calls"]
            runs[variant] = tr
        record["horizons"] = summarize(scene, t, groups, runs)
        trials.append(record)
        print(
            "TRIAL",
            t,
            nxt,
            record["calls"],
            {k: round(record["horizons"]["24"]["new"][k]["mae"], 6) for k in runs},
            flush=True,
        )
    out.write_text(json.dumps(dict(meta=meta, trials=trials), allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=12)
    experiment(p.parse_args())
