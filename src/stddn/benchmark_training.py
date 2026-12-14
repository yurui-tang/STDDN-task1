"""Time isolated STDDN joint training updates on restored training clips, never save parameters."""

import argparse
import copy
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from benchmark_depth_v5 import config_for, sha
from data.data import ChanneledTimeIndexedPedData
from models.training_reuse import reuse_training_state
from models.st_model import odeint
from st_supervisor import Trainer


def snapshot(m):
    def flat(xs):
        t = torch.cat([x.detach().flatten() for x in xs])
        assert torch.isfinite(t).all()
        return t.cpu()

    return dict(
        grad=flat(p.grad for p in m.parameters() if p.grad is not None),
        param=flat(m.parameters()),
    )


def differences(a, b):
    return {
        k: dict(
            max_abs=float((a[k] - b[k]).abs().max()),
            relative_l2=float((a[k] - b[k]).norm() / a[k].norm().clamp_min(1e-12)),
            exact=torch.equal(a[k], b[k]),
        )
        for k in a
    }


def step(trainer, initial, x, mode, seed):
    model = trainer.model
    if initial is not None:
        model.load_state_dict(initial)
        model.init_optimizers(trainer.ft_optimizer)
    model.zero_grad(set_to_none=True)
    for name in ["trajectory", "physics"]:
        trainer.set_requires_grad(model, name, True)
    b = copy.deepcopy(x)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    model.opt_traj.zero_grad()
    model.opt_physics.zero_grad()
    with reuse_training_state(model, mode) as counts:
        result = model(b, lam_1=1.0, lam_2=1.0)
    result["loss"].backward()
    model.opt_traj.step()
    model.opt_physics.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    row = dict(
        seconds=elapsed,
        peak_bytes=torch.cuda.max_memory_allocated(),
        base_bytes=base,
        loss={k: float(v) for k, v in result.items()},
        grid=counts,
    )
    assert all(np.isfinite(v) for v in row["loss"].values())
    return row, snapshot(model)


def main(a):
    path = Path(a.output)
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(4)
    cfg = config_for(a.dataset, "baseline")
    trainer = Trainer(cfg)
    model = trainer.model.train()
    initial = copy.deepcopy(model.state_dict())
    batches = [
        (i, b)
        for i, b in enumerate(trainer.finetune_train_loaders)
        if b.position.size(0) >= a.batch
    ]
    assert len(batches) >= a.rounds
    report = dict(
        settings=vars(a),
        seed=cfg.seed,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        odeint=odeint.__module__,
        lr=trainer.ft_optimizer.defaults["lr"],
        dtype=str(next(model.parameters()).dtype),
        checkpoint=sha(f"experiments/{cfg.exp_name}/train/best_model.pth"),
        files={
            k: sha(k)
            for k in [
                "models/st_model.py",
                "models/depth.py",
                "models/training_reuse.py",
                "benchmark_training.py",
                "data/data.py",
                "st_supervisor.py",
                f"configs/{a.dataset}.yaml",
            ]
        },
        samples=[],
    )
    variants = ["original", "direct", "grid"]
    for r in range(-1, a.rounds):
        idx, d = batches[(r * len(batches) // a.rounds) % len(batches)]
        x = ChanneledTimeIndexedPedData.slice(d, list(range(a.batch)))
        row = dict(
            round=r, loader=idx, shape=list(x.position.shape), order=[], methods={}
        )
        samples = {}
        for mode in variants[r % 3 :] + variants[: r % 3]:
            row["order"].append(mode)
            out, samples[mode] = step(trainer, initial, x, mode, cfg.seed + r)
            row["methods"][mode] = out
            print(
                "STEP",
                a.dataset,
                r,
                mode,
                out["seconds"],
                out["loss"]["loss"],
                out["grid"],
                flush=True,
            )
        for mode in ("direct", "grid"):
            row["methods"][mode]["delta"] = differences(
                samples["original"], samples[mode]
            )
            print("DELTA", mode, row["methods"][mode]["delta"], flush=True)
        report["samples"].append(row)
        path.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["gc", "ucy", "eth", "hotel"])
    p.add_argument("--output", required=True)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--rounds", type=int, default=3)
    main(p.parse_args())
