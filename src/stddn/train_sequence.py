"""Paired short training trajectories, including a second original to quantify numerical noise."""

import argparse
import copy
import json
from pathlib import Path
import torch
from benchmark_training import (
    Trainer,
    ChanneledTimeIndexedPedData,
    config_for,
    differences,
    sha,
    step,
)


def main(a):
    path = Path(a.output)
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(4)
    cfg = config_for(a.dataset, "baseline")
    t = Trainer(cfg)
    t.model.train()
    names = ["original", "repeat", "direct", "grid"]
    models = {k: copy.deepcopy(t.model) for k in names}
    initial = copy.deepcopy(t.model.state_dict())
    batches = [
        (i, b)
        for i, b in enumerate(t.finetune_train_loaders)
        if b.position.size(0) >= a.batch
    ]
    report = dict(
        settings=vars(a),
        seed=cfg.seed,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        lr=t.ft_optimizer.defaults["lr"],
        dtype=str(next(t.model.parameters()).dtype),
        checkpoint=sha(f"experiments/{cfg.exp_name}/train/best_model.pth"),
        files={
            k: sha(k)
            for k in [
                "models/st_model.py",
                "models/depth.py",
                "models/training_reuse.py",
                "benchmark_training.py",
                "train_sequence.py",
                "data/data.py",
                "st_supervisor.py",
                f"configs/{a.dataset}.yaml",
            ]
        },
        samples=[],
    )
    for r in range(-1, a.steps):
        idx, b = batches[(r * len(batches) // a.steps) % len(batches)]
        x = ChanneledTimeIndexedPedData.slice(b, list(range(a.batch)))
        row = dict(
            round=r, loader=idx, shape=list(x.position.shape), order=[], methods={}
        )
        arrays = {}
        for name in names[r % 4 :] + names[: r % 4]:
            row["order"].append(name)
            t.model = models[name]
            mode = "original" if name == "repeat" else name
            row["methods"][name], arrays[name] = step(
                t, initial if r <= 0 else None, x, mode, cfg.seed + r
            )
            steps = [
                int(s["step"]) for s in t.model.opt_traj.state.values() if "step" in s
            ]
            assert steps and max(steps) == max(1, r + 1)
            row["methods"][name]["adam_step"] = max(steps)
        for name in names[1:]:
            row["methods"][name]["delta"] = differences(
                arrays["original"], arrays[name]
            )
        report["samples"].append(row)
        print(
            "SEQUENCE",
            a.dataset,
            r,
            [
                (k, round(v["seconds"], 3), v["loss"]["loss"])
                for k, v in row["methods"].items()
            ],
            row["methods"]["grid"]["delta"],
            flush=True,
        )
        path.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["gc", "ucy", "eth", "hotel"])
    p.add_argument("--output", required=True)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--steps", type=int, default=10)
    main(p.parse_args())
