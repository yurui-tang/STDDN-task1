"""Train only a history proxy. Decoder-conditioned, anchored impulse matching."""

from pathlib import Path
import json, sys, time
import torch
from torch.nn import functional as F
from benchmark_clock_v6 import load, sha
from transport_v8 import restore


def setup(d, root, net):
    source = root / "collect" / (d + ".pt")
    note = json.loads(source.with_suffix(".json").read_text())
    assert sha(source) == note["sha"] and note["teacher"] == sha(
        f"experiments/{net.config.exp_name}/train/best_model.pth"
    )
    clips = torch.load(source, map_location="cpu", weights_only=True)
    rows, lag = (torch.cat(t).cuda() for t in zip(*clips))
    x, a, ctx = rows.split([48, 2, net.config.context_dim], dim=-1)
    w = net.lstm_output.out_features
    off = 0 if hasattr(net, "has_obstacles") else ctx.shape[-1] - w
    h = ctx[:, off : off + w]
    wh = net.concat_ped1.weight[:, off : off + w].contiguous()
    t = x.new_zeros(len(x), 3)
    t[:, 2] = 1
    z = net.concat_ped1(
        torch.cat([ctx, net.relu(net.input_embedding_layer_spatial(a)), t], 1)
    )
    assert z.isfinite().all() and torch.equal(x[:, 46:], a)
    return x, h, z, wh, net.decode_ped1.weight, lag


def response(z, error, wh, wo):
    # Exact change of the frozen decoder at the *same* state, including ReLU flips.
    return F.linear(F.relu(z + F.linear(error, wh)) - F.relu(z), wo)


def train(d, root, net, data, kind, seed, steps=2400):
    dest = root / "weights" / f"{d}_{kind}_{seed}.pt"
    assert not dest.exists()
    torch.manual_seed(seed)
    x, h, z, wh, wo, lag = data
    src = "records/" + d + "_830.pt"
    model = restore(src).requires_grad_(True)
    # Condition the first layer during fitting; fold normalization back on export.
    xm = x.mean(0)
    xs = x.std(0).clamp_min(0.1)
    ys = h.std(0).clamp_min(0.005)
    with torch.no_grad():
        model[0].bias.add_(model[0].weight @ xm)
        model[0].weight.mul_(xs)
    xx = (x - xm) / xs
    end = (lag >= 7).nonzero().flatten()
    assert len(end) > 100
    steps_back = torch.arange(7, -1, -1, device="cuda")
    weights = torch.arange(7, 0, -1, device="cuda").float().reshape(1, 7, 1) / 28
    opt = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.0001)

    def losses(ind):
        err = model(xx[ind]) - h[ind]
        anchored = err[:, 1:] - err[:, :1]
        diff = (anchored / ys).square().mean() + 0.25 * (err / ys).square().mean()
        force = response(z[ind[:, 1:]], anchored, wh, wo)
        local = force.square().mean()
        moment = (force * weights).sum(1).square().mean()
        # Linearized signed miss distance along the closing axis is NOT assumed.
        return torch.stack([diff, local, moment])

    with torch.no_grad():
        normal = losses(end[:: max(1, len(end) // 4096), None] - steps_back).clamp_min(
            1e-14
        )
    coeff = {
        "feature": [1.0, 0.0, 0.0],
        "force": [0.1, 0.9, 0.0],
        "impulse": [0.1, 0.45, 0.45],
    }[kind]
    coeff = x.new_tensor(coeff)
    logs = []
    torch.cuda.synchronize()
    then = time.perf_counter()
    for j in range(steps):
        if j in [int(0.7 * steps), int(0.92 * steps)]:
            opt.param_groups[0]["lr"] *= 0.25
        ind = end[torch.randint(len(end), (256, 1), device="cuda")] - steps_back
        val = losses(ind) / normal
        opt.zero_grad(set_to_none=True)
        (val @ coeff).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if j % 400 == 0 or j + 1 == steps:
            logs.append([j, *val.detach().tolist()])
    with torch.no_grad():
        model[0].weight.div_(xs)
        model[0].bias.sub_(model[0].weight @ xm)
        assert all(t.isfinite().all() for t in model.parameters())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - then
    torch.save(model.state_dict(), dest)
    note = dict(
        dataset=d,
        method=kind,
        seed=seed,
        weight=sha(dest),
        initial=sha(src),
        script=sha("learn_v18.py"),
        steps=steps,
        windows=len(end),
        normal=normal.tolist(),
        history=logs,
        seconds=elapsed,
        train=sha(root / "collect" / (d + ".json")),
    )
    dest.with_suffix(".json").write_text(json.dumps(note, indent=2, allow_nan=False))
    print("TRAINED", d, kind, seed, elapsed, logs[-1], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    d, root, seed = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    tr, _, _ = load(d)
    net = tr.model.pre_model.eval().requires_grad_(False)
    data = setup(d, root, net)
    for k in sys.argv[4:] or ["feature", "force", "impulse"]:
        train(d, root, net, data, k, seed)
