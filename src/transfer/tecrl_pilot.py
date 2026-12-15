"""TEC-RL closed-loop transfer pilot. Execute inside the pinned upstream checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from model.ppo import PPO
from environment.pedsim import Pedsim
from utils.utils import get_args, pack_state, xy2rscnt


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def scene(path, start, steps):
    meta, tracks, goals, _ = np.load(path, allow_pickle=True)
    dt = meta["time_unit"]
    xy = torch.full((len(tracks), steps + 2, 2), torch.nan)
    for i, track in enumerate(tracks):
        for x, y, t in track:
            if start - 1 <= t <= start + steps:
                xy[i, int(t) - start + 1] = torch.tensor([float(x), float(y)])
    keep = xy[:, :2].isfinite().all(dim=(1, 2))
    xy = xy[keep]
    target = torch.tensor(np.asarray(goals, dtype=np.float32))[:, 0, :2][keep]
    return xy[:, 1].clone(), (xy[:, 1] - xy[:, 0]) / dt, target, dt, xy[:, 2:]


def current(model, env, cached):
    v = env.velocity[:, -1]
    goal = xy2rscnt(env.destination - env.position[:, -1], -v, env.direction[:, -1])
    own = model.feature2(torch.cat((v.norm(dim=-1, keepdim=True), goal), dim=-1))
    return torch.cat((own, cached[:, 32:]), dim=-1)


@torch.no_grad()
def rollout(model, initial, seed, method, period, steps, check=False):
    x, v, dest, dt, _ = initial
    env = Pedsim(model.ARGS, dt=dt)
    env.add_pedestrian(x.clone(), v.clone(), dest.clone(), init=True)
    torch.manual_seed(seed)
    calls = 0
    t0 = time.perf_counter()
    for t in range(steps):
        active = env.mask[:, -1] & ~env.arrive_flag[:, -1]
        # Always sample a row for every initial identity to preserve the RNG pairing.
        if method == "live" or t % period == 0:
            rep = model.generate_s(pack_state(*env.get_state()))
            cached = rep
            calls += 1
            if check:
                torch.testing.assert_close(
                    current(model, env, cached)[active], rep[active], rtol=0, atol=0
                )
        elif method == "block":
            rep = cached
        else:
            rep = current(model, env, cached)
        act, _ = model.pi(rep.masked_fill(~active[:, None], 0.0), explore=False)
        act[~active] = torch.nan
        env.action(act[:, 0], act[:, 1], enable_nan_action=True)
    elapsed = time.perf_counter() - t0
    pos = env.position[:, 1:].clone()
    valid = pos.isfinite().all(-1)
    # Carry the last position at the destination after exit for full-cohort scoring.
    idx = (
        torch.arange(1, steps + 1)
        .expand_as(valid)
        .masked_fill(~valid, 0)
        .cummax(1)
        .values
    )
    pos = env.position.gather(1, idx[..., None].expand(-1, -1, 2))
    assert pos.isfinite().all()
    return pos, valid, torch.get_rng_state(), elapsed, calls


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    args = get_args()
    model = PPO(args).eval()
    weights = Path("checkpoint/demonstration/model_final.bin")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    steps = 100
    data = dict(
        seed=a.seed,
        weights=sha(weights),
        torch=torch.__version__,
        device="cpu",
        arch=platform.machine(),
        threads=1,
        steps=steps,
        collisions=True,
        source=sha(Path(__file__)),
        upstream="454cc90fedf2130e84fe8f1caf204c618067a70b",
        runs=[],
    )
    files = [("GC", "*1560-1620*"), ("UCY", "*162-216*")]
    if a.extra:
        files = [("GC", f"*time{t}-{t + 60}_*") for t in (760, 1000, 1100, 1280)]
        files += [("UCY", f"*time{t}-{t + 54}_*") for t in (54, 108)]
    data["extra"] = a.extra
    for ds, pat in files:
        (path,) = (Path("dataset") / ds).glob(pat)
        for frame in [250, 400]:
            initial = scene(path, frame, steps)
            warm = rollout(model, initial, a.seed, "live", 1, 12, check=True)
            test = rollout(model, initial, a.seed, "split", 1, 12)
            assert all(torch.equal(u, v) for u, v in zip(warm[:3], test[:3]))
            variants = [
                ("live", 1),
                ("block", 4),
                ("split", 4),
                ("block", 12),
                ("split", 12),
            ]
            for mode, period in variants[1:]:
                rollout(model, initial, a.seed, mode, period, 14)
            rotate = (a.seed + frame // 50) % len(variants)
            group = {
                f"{mode}_{period}": rollout(model, initial, a.seed, mode, period, steps)
                for mode, period in variants[rotate:] + variants[:rotate]
            }
            ref, valid, rng, _, _ = group["live_1"]
            truth = initial[-1]
            labels = truth.isfinite().all(-1)
            common = torch.stack([r[1] for r in group.values()]).all(0)
            report = dict(
                file=path.name,
                input_sha=sha(path),
                frame=frame,
                n=len(ref),
                dataset=ds,
                dt=initial[3],
                labels=int(labels.sum()),
                common=int(common.sum()),
                paired=True,
                current_exact=True,
                samples={},
            )
            for name, (pos, mask, state, sec, calls) in group.items():
                assert torch.equal(state, rng)
                delta = (pos - ref).norm(dim=-1)
                report["samples"][name] = dict(
                    seconds=sec,
                    refresh=calls,
                    shift=float(delta.mean()),
                    common_shift=float(delta[common].mean()),
                    mae=float((pos - truth).norm(dim=-1)[labels].mean()),
                    valid=int(mask.sum()),
                    mask_diff=int((mask != valid).sum()),
                )
            data["runs"].append(report)
            print(
                ds,
                frame,
                len(ref),
                {
                    k: (round(v["seconds"], 3), round(v["shift"], 4))
                    for k, v in report["samples"].items()
                },
                flush=True,
            )
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
