"""Distill the change in a frozen history encoder from training trajectories only."""

import argparse
import json
import time
from pathlib import Path
import torch
from torch import nn
import yaml


def estimator(outputs):
    return nn.Sequential(
        nn.Linear(48, 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, outputs),
    )


def codes(net, x):
    z = net.relu1(net.history_encoder(x))
    return net.lstm_output(net.history_LSTM(z)[1][0][0])


def train_from_raw(net, cfg, dataset, seed, output, steps=2400):
    from data.data import RawData
    import hashlib

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    paths = yaml.safe_load(Path(cfg.data_config).read_text())["train"]
    inputs = []
    offsets = []
    n = 0
    lag = 24
    for name in paths:
        d = RawData()
        if hasattr(cfg, "grid_size"):
            d.load_trajectory_data(name, cfg.grid_size)
        else:
            d.load_trajectory_data(name)
        x = torch.cat((d.position, d.velocity, d.acceleration), -1).transpose(0, 1)
        z = nn.functional.pad(x, (0, 0, 7, 0)).unfold(1, 8, 1).transpose(-1, -2)
        good = torch.isfinite(x[..., 0])
        idx = good.nonzero()
        x = z[good].nan_to_num()
        # A lag pair never crosses a gap or changes agent identity.
        count = torch.arange(len(idx))
        reset = torch.ones(len(idx), dtype=torch.bool)
        reset[1:] = (idx[1:, 0] != idx[:-1, 0]) | (idx[1:, 1] != idx[:-1, 1] + 1)
        bound = count - torch.where(reset, count, 0).cummax(0).values
        offsets.append(bound.clamp_max(lag))
        inputs.append(x)
        n += len(x)
        print("TRAIN", name, len(x), flush=True)
    x = torch.cat(inputs).cuda()
    spans = torch.cat(offsets).cuda()
    with torch.no_grad():
        y = torch.cat([codes(net, z) for z in x.split(2048)])
    assert y.isfinite().all()
    x = x.flatten(1)
    xm = x.mean(0)
    xs = x.std(0).clamp_min(0.1)
    ym = y.mean(0)
    ys = y.std(0).clamp_min(0.005)
    x = (x - xm) / xs
    y = (y - ym) / ys
    proxy = estimator(y.shape[-1]).cuda()
    opt = torch.optim.AdamW(proxy.parameters(), lr=0.003)
    losses = []
    for i in range(steps):
        if i in [int(steps * 0.7), int(steps * 0.92)]:
            opt.param_groups[0]["lr"] *= 0.25
        now = torch.randint(n, (512,), device="cuda")
        old = now - (torch.rand(512, device="cuda") * (spans[now] + 1)).long()
        ix = torch.cat([now, old])
        err = proxy(x[ix]) - y[ix]
        left, right = err.chunk(2)
        loss = (left - right).square().mean() + 0.25 * err.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 300 == 0 or i == steps - 1:
            losses.append([i, float(loss)])
    with torch.no_grad():
        proxy[0].weight.div_(xs)
        proxy[0].bias.sub_(proxy[0].weight @ xm)
        proxy[-1].weight.mul_(ys[:, None])
        proxy[-1].bias.mul_(ys).add_(ym)
    torch.cuda.synchronize()
    note = dict(
        dataset=dataset,
        seed=seed,
        steps=steps,
        n=n,
        files={str(p): sha(p) for p in paths},
        losses=losses,
        seconds=time.perf_counter() - begin,
        source=sha("transport_v8.py"),
        params=sum(p.numel() for p in proxy.parameters()),
    )
    torch.save(proxy.state_dict(), output)
    note["weight"] = sha(output)
    Path(output + ".json").write_text(json.dumps(note, allow_nan=False))
    print("FITTED", note, flush=True)


def restore(path):
    weights = torch.load(path, weights_only=True, map_location="cuda")
    model = estimator(len(weights["4.bias"])).cuda().eval()
    model.load_state_dict(weights)
    return model.requires_grad_(False)


class HistoryTransport:
    def __init__(self, net, history, student, mode):
        self.student = student
        self.mode = mode
        self.buf = history.nan_to_num().flatten(-2).contiguous()
        self.anchor = None
        self.first = hasattr(net, "has_obstacles")

    def refresh(self, cached, history):
        self.first = len(cached) == 4
        h = cached[0] if self.first else cached[1]
        if self.anchor is None:
            self.anchor = torch.empty_like(h)
        self.anchor.copy_(self.student(history.flatten(-2)))

    def apply(self, static):
        z = self.student(self.buf)
        w = z.size(-1)
        d = z - self.anchor
        if self.first:
            return torch.cat(
                (static[..., :w] + d if self.mode == "delta" else z, static[..., w:]),
                -1,
            )
        return torch.cat(
            (static[..., :-w], static[..., -w:] + d if self.mode == "delta" else z), -1
        )

    def append(self, p, v, a):
        self.buf.copy_(
            torch.cat((self.buf[..., 6:], torch.cat((p, v, a), -1).nan_to_num()), -1)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("output")
    parser.add_argument("--seed", type=int, default=830)
    parser.add_argument("--steps", type=int, default=2400)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    from benchmark_clock_v6 import load

    trainer, _, _ = load(args.dataset)
    train_from_raw(
        trainer.model.pre_model,
        trainer.model.config,
        args.dataset,
        args.seed,
        args.output,
        args.steps,
    )
