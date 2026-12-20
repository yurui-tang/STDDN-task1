"""Paired queries in altered coordinate frames, teacher remains frozen."""
from pathlib import Path
import sys, time, json
import torch
from benchmark_clock_v6 import load, sha
from transport_v8 import restore, codes
from learn_v18 import setup
from quotient_v19 import project, block


@torch.no_grad()
def pairs(data, net, seed, count=131072):
    x, h, _, _, _, lag = data
    torch.manual_seed(seed)
    eligible = (lag >= 7).nonzero().flatten()
    t = eligible[torch.randint(len(eligible), (count,), device=x.device)]
    ix = torch.stack([t - torch.randint(1, 8, (count,), device=x.device), t], 1)
    a = x[ix].reshape(-1, 2, 8, 3, 2)
    # One rigid change of coordinates shared by BOTH windows; velocity and acceleration rotate too.
    theta = (torch.rand(count, device=x.device) * 2 - 1) * torch.pi
    c, s = theta.cos(), theta.sin()
    R = torch.stack([c, s, -s, c], 1).reshape(-1, 2, 2)
    start = a[:, 0, -1, 0].clone()
    shift = (torch.rand(count, 1, 1, 2, device=x.device) * 2 - 1) * 10
    b = a.clone()
    b[:, :, :, 0] -= start[:, None, None]
    b = (b.view(count, -1, 2) @ R).view_as(a)
    b[:, :, :, 0] += shift
    # Do not translate all-zero padding in early histories.
    b.masked_fill_((a == 0).all((-2, -1), keepdim=True), 0)
    bh = torch.cat([codes(net, p) for p in b.reshape(-1, 8, 6).split(4096)]).view_as(
        h[ix]
    )
    assert bh.isfinite().all()
    return (a.flatten(2), h[ix]), (b.flatten(2), bh)


def train(root, d, seed, kind, net, banks, steps=6000):
    dest = root / "weights" / f"{d}_{kind}_{seed}.pt"
    assert not dest.exists()
    torch.manual_seed(seed + 91)
    src = f"records/{d}_830.pt"
    model = restore(src)
    off, wh = block(net)
    if kind in ("orbit", "wide"):
        x, h = (torch.cat(v) for v in zip(*banks))
    else:
        x, h = banks[0]
    if kind in ("thin", "orbit", "fold"):
        model[-1] = project(wh, model[-1])
        h = h @ wh.T
    xm = x.mean((0, 1))
    xs = x.std((0, 1)).clamp_min(0.15)
    ym = h.mean((0, 1))
    ys = h.std((0, 1)).clamp_min(0.005)
    logs = []
    torch.cuda.synchronize()
    begin = time.perf_counter()
    if kind != "fold":
        model[0].bias.add_(model[0].weight @ xm)
        model[0].weight.mul_(xs)
        model[-1].weight.div_(ys[:, None])
        model[-1].bias.sub_(ym).div_(ys)
        x = (x - xm) / xs
        h = (h - ym) / ys
        model.requires_grad_(True)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        torch.manual_seed(seed + 37)
        for j in range(steps):
            if j in (4200, 5400):
                opt.param_groups[0]["lr"] *= 0.25
            # Natural-only and augmented controls draw exactly the same physical pairs.
            ix = torch.randint(2 * len(banks[0][0]), (512,), device=x.device) % len(x)
            err = model(x[ix]) - h[ix]
            delta = (err[:, 1] - err[:, 0]).square().mean()
            loss = delta + 0.03 * err.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if j % 1000 == 0 or j + 1 == steps:
                logs.append([j, float(loss.detach()), float(delta.detach())])
        model.requires_grad_(False)
        model[0].weight.div_(xs)
        model[0].bias.sub_(model[0].weight @ xm)
        model[-1].weight.mul_(ys[:, None])
        model[-1].bias.mul_(ys).add_(ym)
    else:
        steps = 0
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    assert all(p.isfinite().all() for p in model.parameters())
    torch.save(model.state_dict(), dest)
    note = dict(
        dataset=d,
        method=kind,
        seed=seed,
        weight=sha(dest),
        initial=sha(src),
        script=sha("learn_v19.py"),
        compiler=sha("quotient_v19.py"),
        steps=steps,
        pairs=len(x),
        params=sum(p.numel() for p in model.parameters()),
        width=model[-1].out_features,
        rank=int(torch.linalg.matrix_rank(wh.double())),
        history=logs,
        seconds=elapsed,
        train=sha(root / "collect" / (d + ".json")),
    )
    dest.with_suffix(".json").write_text(json.dumps(note, indent=2, allow_nan=False))
    print("FITTED", kind, elapsed, logs[-1:], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    d, root, seed = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    tr, _, _ = load(d)
    net = tr.model.pre_model.eval().requires_grad_(False)
    data = setup(d, root, net)
    t = time.perf_counter()
    banks = pairs(data, net, seed)
    torch.cuda.synchronize()
    print("BANK", d, seed, time.perf_counter() - t, flush=True)
    for k in sys.argv[4:] or ["fold", "plain", "thin", "wide", "orbit"]:
        if not (root / "weights" / f"{d}_{k}_{seed}.json").exists():
            train(root, d, seed, k, net, banks)
