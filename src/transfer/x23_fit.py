"""Fit equal-cost students from the calibration prefix only. No validation selection."""
import math
import torch
from x23_core import (
    ARCH,
    OUT,
    SEEDS,
    SPLIT,
    Teacher,
    advance,
    frames,
    init,
    save,
    sha,
    student,
    sync,
    transition,
)

STEPS = 2400


@torch.no_grad()
def bank(net, fs):
    xs = []
    hs = []
    gs = []
    pairs = []
    special = []
    offset = 0
    # Teacher paths: recorded inputs, autoregressive, and periodic teacher restarts.
    for restart in (1, 0, 12):
        h0 = None
        previous = None
        age = 0
        for t, ((ids, obs), (nxt, obs2)) in enumerate(zip(fs, fs[1:])):
            reset = t == 0 or (restart > 1 and t % restart == 0)
            if restart == 1 or reset:
                x = obs
            if not ids:
                x = obs2
                previous = None
                continue
            age = 0 if reset or ids != previous else age + 1
            h = net.encode(x)
            u = net.pre(h, x)
            feat = net.features(x)
            xs.append(feat)
            hs.append(h)
            gs.append(u)
            # Pairs for a *continuing* agent, same roster over lag interval.
            if age:
                for i, a in enumerate(ids):
                    if a not in nxt:
                        continue
                    for lag in range(1, min(7, age) + 1):
                        pair = (offset + i - lag * len(ids), offset + i)
                        pairs.append(pair)
                        if age - lag <= 1:
                            special.append(pair)
            if restart != 1:
                x = advance(x, net.b(u.relu()), transition(ids, nxt), obs2)
            offset += len(ids)
            previous = ids
    x, h, g = map(torch.cat, (xs, hs, gs))
    assert torch.isfinite(h).all() and torch.isfinite(x).all()
    return (
        x,
        h,
        g,
        torch.tensor(pairs, device="cuda"),
        torch.tensor(special, device="cuda"),
    )


def action_axes(net, g, scale):
    # V22's E[J^T J] at the final one-ReLU head, restricted to the cached branch.
    gates = (g > 0).double()
    w = net.a.weight[:, : net.wid].double() * scale.double()
    b = net.b.weight.double()
    gram = w.T @ ((gates.T @ gates / len(gates)) * (b.T @ b)) @ w
    val, U = torch.linalg.eigh((gram + gram.T) / 2)
    assert val.min() > -1e-8 and val.max() > 0
    U *= torch.sign(U[U.abs().argmax(0), torch.arange(len(val), device="cuda")])
    val = val.clamp_min(0)
    return U.float(), (val / val.mean()).float()


def fit(net, data, mode, seed, key):
    dst = OUT / f"{key}_{mode}_{seed}.pt"
    rec = dst.with_suffix(".json")
    if rec.exists():
        return
    start = sync()
    torch.manual_seed(seed)
    x, h, g, pairs, special = data
    xm = x.mean(0)
    xs = x.std(0).clamp_min(0.1)
    hm = h.mean(0)
    hs = h.std(0).clamp_min(0.005)
    rot, sal = action_axes(net, g, hs)
    if mode == "pool":
        rot = torch.eye(net.wid, device="cuda")
        sal = torch.ones_like(sal)
    raw = x[:512]
    x = (x - xm) / xs
    target = ((h - hm) / hs) @ rot
    model = student(x.shape[1], net.wid)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.0001, fused=True
    )
    batch = 384
    log = []
    for i in range(STEPS):
        if i in (int(0.7 * STEPS), int(0.9 * STEPS)):
            opt.param_groups[0]["lr"] *= 0.25
        take = pairs[torch.randint(len(pairs), (batch,), device="cuda")]
        alt = special[torch.randint(len(special), (batch // 4,), device="cuda")]
        if mode == "phase":
            take[: batch // 4] = alt
        e = model(x[take]) - target[take]
        delta = (e[:, 1] - e[:, 0]).square()
        loss = (delta * (0.9 * sal + 0.1)).mean() + 0.03 * e.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if i % 400 == 0 or i == STEPS - 1:
            log.append([i, loss.item()])
    model.requires_grad_(False).eval()
    check = (model(x[:512]) @ rot.T) * hs
    model[0].weight.div_(xs)
    model[0].bias.sub_(model[0].weight @ xm)
    last = model[-1]
    last.weight.copy_((rot @ last.weight) * hs[:, None])
    last.bias.zero_()
    err = (check.diff(dim=0) - model(raw).diff(dim=0)).abs().max().item()
    assert err < 0.0002 and all(math.isfinite(y) for _, y in log), err
    secs = sync() - start
    torch.save(model.state_dict(), dst)
    save(
        rec,
        dict(
            key=key,
            weight=sha(dst),
            seed=seed,
            mode=mode,
            seconds=secs,
            updates=STEPS,
            log=log,
            export_max_abs=err,
        ),
    )
    print("fit", key, mode, seed, round(secs, 2), log[-1], err, flush=True)


def main():
    init()
    for arch in ARCH:
        for scene in SPLIT:
            key = arch + "_" + scene
            fs, info = frames(scene, True)
            net = Teacher(arch, scene)
            if all(
                (OUT / f"{key}_{mode}_{seed}.json").exists()
                for seed in SEEDS
                for mode in ["pool", "phase"]
            ):
                continue
            start = sync()
            data = bank(net, fs)
            secs = sync() - start
            save(
                OUT / f"{key}_bank.json",
                dict(
                    key=key,
                    info=info,
                    seconds=secs,
                    teacher=net.digest,
                    sizes=[list(x.shape) for x in data],
                ),
            )
            print("bank", key, [x.size() for x in data], secs, flush=True)
            for seed in SEEDS:
                for mode in ["pool", "phase"]:
                    fit(net, data, mode, seed, key)


if __name__ == "__main__":
    main()
