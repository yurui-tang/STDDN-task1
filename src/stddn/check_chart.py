"""Independent torch evaluation for the V12 chart, including one-person interventions."""

from pathlib import Path
import argparse
import copy
import json
import torch
from chart_v12 import compile_tables
from topology_v9 import nearest


def reference(p, v, a, ref, params, obs=False):
    # This reference follows the 90 degree / radius 4 configuration of the four checkpoints.
    import math

    tab, k, cos, radius = params
    assert abs(cos - math.cos(3.14 * 90 / 180)) < 1.0e-8
    ix, mask = nearest(p, ref, v, k, 90, radius)
    count = mask.sum(-1)
    batch = torch.arange(len(p), device=p.device)[:, None, None]
    s = v.norm(dim=-1)
    b = a.norm(dim=-1)

    def mean(f):
        return f.masked_fill(~mask.bool(), 0.0).sum(-1) / count.clamp_min(1.0)

    diff = ref[batch, ix] - p[:, :, None]
    x = [torch.ones_like(s), s, b, mean(diff.norm(dim=-1))]
    if not obs:
        x.extend(
            [
                mean(s[batch, ix]),
                mean(b[batch, ix]),
                mean((diff + v[batch, ix] - v[:, :, None]).norm(dim=-1)),
                mean(count[batch, ix]),
            ]
        )
    else:
        x.extend([torch.zeros_like(s)] * 4)
    x = torch.stack(x, -1)

    def apply(values):
        return (tab[count.long()] * values[..., None]).sum(-2)

    minimal = x.clone()
    minimal[..., 3:] = x.new_tensor([2.0, 1.2, 0.4, 2.2, 2.0])
    return apply(x), apply(minimal), count, ix, mask


@torch.inference_mode()
def turn(g, params, scene, start):
    # One random moving person per validation frame. Intervention only changes its velocity.
    gen = torch.Generator().manual_seed(7312)
    pos = scene.position[start:]
    vel = scene.velocity[start:]
    acc = scene.acceleration[start:]
    valid = torch.cat((pos, vel, acc), -1).isfinite().all(-1) & (
        vel.norm(dim=-1) > 1.0e-4
    )
    who = (
        torch.rand(valid.shape, generator=gen)
        .to(pos.device)
        .masked_fill(~valid, -1)
        .argmax(-1)
    )
    frames = valid.any(-1).nonzero().flatten()
    values = []
    for ts in frames.split(16):
        p, v, a = pos[ts], vel[ts], acc[ts]
        j = who[ts]
        r = torch.arange(len(ts), device=p.device)
        t = p.new_zeros((*p.shape[:-1], 3))
        t[..., 2] = 1

        def step(w):
            z, c, d, ix, m = reference(p, w, a, p, params)
            y = g([torch.cat((p, w, a), -1), m, ix], t, trim_terminal=True)
            return [
                q[r, j]
                for q in (y, z, c, d, ix.masked_fill(~m.bool(), -1).sort(-1).values)
            ]

        f, z, c, d, ids = step(v)
        w = v.clone()
        w[r, j] = torch.stack((-v[r, j, 1], v[r, j, 0]), -1)
        h, u, b, e, other = step(w)
        # V11 sees identical magnitudes and fixed messages, hence returns f for this branch.
        term = h - f

        def err(pred):
            return (term - pred).norm(dim=-1)

        values.append(
            torch.stack(
                [d, e, (ids != other).any(-1).float(), err(0), err(b - c), err(u - z)],
                1,
            )
        )
    vals = torch.cat(values).cpu().double()
    assert vals.isfinite().all()
    diff = vals[:, 0] != vals[:, 1]
    swapped = ~diff & (vals[:, 2] > 0)
    out = {}
    for k, mask in [
        ("change", diff),
        ("swap", swapped),
        ("same", ~diff & ~swapped),
        ("all", torch.ones_like(diff)),
    ]:
        arr = vals[mask, 3:]
        out[k] = dict(
            n=len(arr),
            sum=arr.sum(0).tolist(),
            wins=int((arr[:, 2] < arr[:, 0]).sum()),
            worse=int((arr[:, 2] > arr[:, 0] + 1.0e-6).sum()),
        )
    return out


@torch.inference_mode()
def match(params, obstacle):
    from chart_kernel import chart

    # Exercise dense saturated neighborhoods, missing slots, zero velocity and a dead anchor.
    gen = torch.Generator().manual_seed(802)

    def rand(n):
        return torch.randn((1, n, 2), generator=gen).cuda()

    error = 0.0
    for n in [9, 53, 166, 271]:
        p, v, a = rand(n), rand(n), rand(n)
        p[:, 1] = float("nan")
        v[:, 1] = float("nan")
        v[:, 5] = 0
        r = rand(17) if obstacle else p
        gold, _, d, _, _ = reference(p, v, a, r, params, obstacle)
        res = torch.empty_like(gold)
        key = torch.empty(n, dtype=torch.int32, device=p.device)
        y = torch.ones_like(gold)
        y[:, 1] = float("nan")
        chart(p, v, a, r, params, obstacle, res, key, "retain", y)
        assert (d == key).all() and (res[:, 1] == 0).all()
        actual = chart(p, v, a, r, params, obstacle, res, key, "plain", None)
        torch.testing.assert_close(
            actual, gold, rtol=2.0e-5, atol=2.0e-5, equal_nan=True
        )
        error = max(error, float((actual - gold).abs().nan_to_num().max()))
        closed = chart(p, v, a, r, params, obstacle, res, key, "retain", None)
        torch.testing.assert_close(closed, y, rtol=2.0e-5, atol=2.0e-5, equal_nan=True)
        shift = p.new_tensor([7.0, -11.0])
        moved = chart(
            p + shift, v, a, r + shift, params, obstacle, res, key, "plain", None
        )
        torch.testing.assert_close(
            moved, actual, rtol=2.0e-5, atol=2.0e-5, equal_nan=True
        )
    return error


@torch.inference_mode()
def check(name, output):
    from benchmark_topology import execute
    from benchmark_clock_v6 import load, sha
    from benchmark_state_v7 import digest
    from transport_v8 import restore

    tr, scene, start = load(name)
    cfg = tr.model.config
    cfg.proxy = restore(f"records/{name}_830.pt")
    cfg.charts = compile_tables(tr.model.pre_model, cfg)
    out = dict(
        scene=digest(scene),
        source={
            p: sha(p)
            for p in [
                "check_chart.py",
                "chart_v12.py",
                "chart_kernel.py",
                "benchmark_topology.py",
                "topology_v9.py",
            ]
        },
        kernel_max_abs=[match(p, i == 1) for i, p in enumerate(cfg.charts)],
    )
    out["turn"] = turn(tr.model.pre_model.egnn, cfg.charts[0], scene, start)
    cut = start + (scene.num_frames - start) // 2
    altered = copy.copy(scene)
    for field in [
        "position",
        "velocity",
        "acceleration",
        "self_features",
        "self_hist_features",
    ]:
        x = getattr(scene, field).clone()
        x[cut:] += 13.5
        setattr(altered, field, x)
    for protocol in ["entry", "window"]:
        tr.injection = protocol

        def sim(m, sc=scene):
            return execute(tr, sc, start, m, 12)[-1]

        full = sim("live")
        exact = sim("retain_1")
        orig = sim("retain_12")
        pert = sim("retain_12", altered)
        for k in full:
            torch.testing.assert_close(
                exact[k], full[k], atol=0, rtol=0, equal_nan=True
            )
            torch.testing.assert_close(
                orig[k][:cut], pert[k][:cut], atol=0, rtol=0, equal_nan=True
            )
        changed = int(((orig["pos"][cut:] - pert["pos"][cut:]).abs() > 0).sum())
        assert changed
        out[protocol] = dict(
            equal_period_one=True, unchanged_before=cut, changed_after=changed
        )
    print(name, out, flush=True)
    with (output / (name + ".json")).open("x") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.dataset, args.out)
