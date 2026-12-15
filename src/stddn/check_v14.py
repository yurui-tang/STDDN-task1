"""Measure previously indistinguishable neighborhoods, rotations and implementation parity."""

from pathlib import Path
import argparse
import copy
import json
import torch
from benchmark_clock_v6 import load, sha
from benchmark_topology import execute
from benchmark_state_v7 import digest
from chart_v12 import compile_tables
from controls_v14 import FreeGraph
from check_chart import reference
from kernel_v14 import evaluate
from poly_v14 import CENTER, Polynomial, compile_poly, expanded
from test_poly_v14 import lift
from transport_v8 import restore


def states(p, v, a, params):
    old, _, k, ids, mask = reference(p, v, a, p, params)
    rows = torch.arange(len(p), device=p.device)[:, None, None]
    own = torch.stack([v.norm(dim=-1), a.norm(dim=-1)], -1)
    dp = p[rows, ids] - p[:, :, None]
    z = torch.cat(
        [
            dp.norm(dim=-1, keepdim=True),
            own[rows, ids],
            (dp + v[rows, ids] - v[:, :, None]).norm(dim=-1, keepdim=True),
            k[rows, ids, None],
        ],
        -1,
    )
    return old, lift(own, z, mask), k.long(), ids, mask


def compare(g, p, v, a, params, tab):
    old, x, k, ids, mask = states(p, v, a, params)
    t = torch.zeros_like(p[..., 0:1]).expand(-1, -1, 3).clone()
    t[..., 2] = 1
    h = g([torch.cat([p, v, a], -1), mask, ids], t, trim_terminal=True)
    y = x[..., None] * tab[k]
    return (
        h,
        old,
        y[..., :36, :].sum(-2),
        y.sum(-2),
        k,
        ids.masked_fill(~mask.bool(), -1).sort(-1).values,
    )


def intervention(scene, start, g, params, tab):
    p, v, a = [b[start:] for b in (scene.position, scene.velocity, scene.acceleration)]
    valid = torch.cat([p, v, a], -1).isfinite().all(-1) & (v.norm(dim=-1) > 1e-4)
    who = (
        torch.rand(valid.shape, generator=torch.Generator().manual_seed(7312))
        .to(p.device)
        .masked_fill(~valid, -1)
        .argmax(-1)
    )
    results = []
    for ts in valid.any(-1).nonzero().flatten().split(16):
        r = torch.arange(len(ts), device=p.device)
        j = who[ts]

        def outputs(w):
            return [x[r, j] for x in compare(g, p[ts], w, a[ts], params, tab)]

        y = outputs(v[ts])
        w = v[ts].clone()
        w[r, j] = torch.stack([-w[r, j, 1], w[r, j, 0]], -1)
        z = outputs(w)
        change = y[4] != z[4]
        swap = ~change & (y[5] != z[5]).any(-1)
        delta = z[0] - y[0]
        results.append(
            torch.stack(
                [change, swap, delta.norm(dim=-1)]
                + [(delta - (z[i] - y[i])).norm(dim=-1) for i in range(1, 4)],
                1,
            )
        )
    raw = torch.cat(results).double().cpu()
    assert raw.isfinite().all()

    def summary(a):
        x = a[:, 2:]
        return dict(
            n=len(x),
            sums=x.sum(0).tolist(),
            wins=int((x[:, -1] < x[:, 1]).sum()),
            losses=int((x[:, -1] > x[:, 1]).sum()),
            p99=x.quantile(0.99, dim=0).tolist(),
        )

    return dict(
        all=summary(raw),
        swap=summary(raw[raw[:, 1] > 0]),
        change=summary(raw[raw[:, 0] > 0]),
        stable=summary(raw[raw[:, :2].sum(1) == 0]),
    )


def parity(params, tab):
    err = []
    for n in (9, 53, 166, 271):
        torch.manual_seed(n + 411)
        p, v, a = torch.randn(3, 1, n, 2, device="cuda").unbind()
        p[:, 2] = float("nan")
        v[:, 2] = float("nan")
        v[:, 1] = 0
        _, x, k, *_ = states(p, v, a, params)
        expected = (x[..., None] * tab[k]).sum(-2)
        res = torch.zeros_like(expected[0])
        center = tab.new_tensor(CENTER)

        def calc(exact=None):
            return evaluate(p, v, a, params, tab, center, res, exact)[None]

        val = calc()
        torch.testing.assert_close(val, expected, atol=2e-5, rtol=2e-5, equal_nan=True)
        err.append(float((val - expected).abs().nan_to_num().max()))
        exact = torch.randn_like(expected)
        calc(exact)
        torch.testing.assert_close(
            calc()[0, p[0, :, 0].isfinite()],
            exact[0, p[0, :, 0].isfinite()],
            rtol=1e-5,
            atol=1e-5,
        )
    return err


def alias(g, params, tab):
    # All move in +x, neighbors share x and therefore cannot see each other.
    # Switching distance dispersion leaves all seven V12 statistics unchanged.
    radii = tab.new_tensor([0, 0.1, 0.25, 0.5, 0.75, 1.0])
    p = tab.new_zeros(len(radii), 6, 2)
    p[:, 3:] = float("nan")
    p[:, 1:3, 0] = 0.8
    p[:, 1, 1] = ((2 - radii) ** 2 - 0.64).sqrt()
    p[:, 2, 1] = -((2 + radii) ** 2 - 0.64).sqrt()
    v = torch.zeros_like(p)
    v[..., 0] = 1.2
    h, old, mean, new, k, ids = compare(g, p, v, v / 3, params, tab)
    assert (k[:, 0] == 2).all() and (k[:, 1:] == 0).all()
    delta = h[:, 0] - h[:1, 0]
    return {
        key: (delta - (x[:, 0] - x[:1, 0])).norm(dim=-1).tolist()
        for key, x in [("v12", old), ("mean", mean), ("v14", new), ("signal", h * 0)]
    }


def check_order(g):
    gen = torch.Generator().manual_seed(151)
    g = copy.deepcopy(g).cpu().double()
    c = torch.tensor(CENTER, dtype=torch.double)
    tab = compile_poly(g, 6, eps=0.0001)
    out = {}
    for k in (2, 3, 4, 5, 6):
        dz = torch.randn(96, k, 5, dtype=c.dtype, generator=gen)
        dx = torch.randn(96, 2, dtype=c.dtype, generator=gen)
        errors = []
        for t in (0.1, 0.05, 0.025, 0.0125):
            own = c[:2] + t * dx
            z = c[2:] + t * dz
            h = expanded(g, k, own, z)
            f = lift(own, z, torch.ones_like(z[..., 0]))
            errors.append(
                [
                    float((h - f[:, :j] @ tab[k, :j]).norm(dim=-1).mean())
                    for j in (8, 36, 51)
                ]
            )
        out[k] = errors
    return out


@torch.inference_mode()
def run(d, out):
    torch.set_num_threads(1)
    tr, scene, start = load(d)
    cfg = tr.model.config
    g = tr.model.pre_model.egnn
    cfg.proxy = restore(f"records/{d}_830.pt")
    cfg.charts = compile_tables(tr.model.pre_model, cfg)
    params = cfg.charts[0]
    tab = compile_poly(g, cfg.topk_ped)
    cfg.poly = (tab, tab.new_tensor(CENTER), "quad")
    cfg.direct_lstm = False
    meta = dict(
        digest=digest(scene),
        checkpoint=sha(f"experiments/{cfg.exp_name}/train/best_model.pth"),
        source={
            x: sha(x)
            for x in [
                "check_v14.py",
                "test_poly_v14.py",
                "poly_v14.py",
                "kernel_v14.py",
                "topology_v9.py",
                "controls_v14.py",
                "check_chart.py",
            ]
        },
    )
    record = dict(
        meta=meta,
        parity=parity(params, tab),
        alias=alias(g, params, tab),
        order=check_order(g),
        turn=intervention(scene, start, g, params, tab),
    )
    cut = (start + scene.num_frames) // 2
    other = copy.copy(scene)
    for k in [
        "position",
        "velocity",
        "acceleration",
        "self_features",
        "self_hist_features",
    ]:
        x = getattr(scene, k).clone()
        x[cut:] += 13.5
        setattr(other, k, x)
    for inj in ["window", "entry"]:
        tr.injection = inj
        cfg.spatial_cls = Polynomial

        def sim(name, s=scene):
            return execute(tr, s, start, name, 12)[-1]

        exact = sim("live")
        replay = sim("retain_1")
        for k in exact:
            torch.testing.assert_close(
                exact[k], replay[k], atol=0, rtol=0, equal_nan=True
            )
        for cls in (Polynomial, FreeGraph):
            cfg.spatial_cls = cls
            counted = []
            handles = [
                m.register_forward_pre_hook(lambda *args: counted.append(1))
                for m in (g, getattr(tr.model.pre_model, "egnn_obs", None))
                if m is not None
            ]
            try:
                left = sim("retain_12")
                right = sim("retain_12", other)
            finally:
                for h in handles:
                    h.remove()
            assert bool(counted) == (cls is Polynomial)
            for k in left:
                torch.testing.assert_close(
                    left[k][:cut], right[k][:cut], atol=0, rtol=0, equal_nan=True
                )
            diff = int(((left["pos"][cut:] - right["pos"][cut:]).abs() > 0).sum())
            assert diff > 0
            record[inj + cls.__name__] = dict(
                period_one=True,
                prefix=cut,
                changed=diff,
                encoder_hook_seen=bool(counted),
            )
    with (out / f"{d}.json").open("x") as f:
        json.dump(record, f, allow_nan=False)
    print("checked", d, record["parity"], record["turn"]["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    run(a.dataset, a.out)
