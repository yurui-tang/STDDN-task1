"""Chronological calibration and frozen, reset suffixes for four STDDN scenes."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from benchmark_clock_v6 import load, metadata, run, setup
from benchmark_depth_v5 import RISK, fresh_batch, sha
from models.st_model import _new_pedestrian_flags, _observation_flags
from protocol_v7 import pool, select, frozen
from utils.utils import post_process


def window(original, start, phase):
    end = len(original.position)
    split = start + 2 * (end - start) // 5
    if phase == "cal":
        end = split
    elif phase == "eval":
        active = torch.isfinite(original.position[split:]).all(-1).any(-1)
        start = split + int(active.nonzero()[0].item())
    scene = copy.copy(original)
    # Keep original indices and the observed prefix. Never expose suffix frames to calibration.
    for name, x in vars(original).items():
        if torch.is_tensor(x) and x.dim() and x.shape[0] == len(original.position):
            setattr(scene, name, x[:end])
    scene.num_frames = scene.dataset_len = end
    return scene, start, split


def digest(scene):
    dig = hashlib.sha256()
    for key in (
        "position",
        "velocity",
        "acceleration",
        "mask_p",
        "mask_p_pred",
        "labels",
        "waypoints",
        "obstacles",
    ):
        x = getattr(scene, key).detach().contiguous().cpu().numpy()
        dig.update(str((key, x.shape, x.dtype)).encode())
        dig.update(x.tobytes())
    return dig.hexdigest()


def score(scene, start, outputs):
    valid = scene.mask_p_pred.bool().clone()
    valid[: start + 1] = False
    assert valid.any() and torch.isfinite(scene.labels[valid]).all()
    labels = scene.labels[..., :2]
    filled = {
        k: post_process(scene, p.clone(), m, valid.long())
        for k, (p, m) in outputs.items()
    }
    times = torch.arange(len(valid), device=valid.device)[:, None]
    last = valid & (times == (valid * times).amax(0))
    info = {}
    for k, (p, m) in outputs.items():
        f = filled[k]
        live = valid & torch.isfinite(p).all(-1)
        assert torch.isfinite(f[valid]).all()
        common = live & torch.isfinite(outputs["full"][0]).all(-1)
        residual = (f - labels).norm(dim=-1)
        deviation = (f - filled["full"]).norm(dim=-1)
        # Only predicted pairs with both endpoints present, count each pair once.
        raw = p[start + 1 :]
        pair = live[start + 1 :, :, None] & live[start + 1 :, None, :]
        close = ((raw[:, :, None] - raw[:, None, :]).square().sum(-1) < 0.25) & pair
        hits = int(torch.triu(close, diagonal=1).sum())
        info[k] = dict(
            n=int(valid.sum()),
            mae=float(residual[valid].mean()),
            fde=float(residual[last].mean()),
            drift=float(deviation[valid].mean()),
            coverage=float(live.sum() / valid.sum()),
            common_n=int(common.sum()),
            common_drift=float(deviation[common].mean()),
            common_mae=float(residual[common].mean()),
            contacts=hits,
            pair_frames=int(torch.triu(pair, diagonal=1).sum()),
            blocks=[],
        )
        for a in range(start + 1, len(valid), 96):
            b = min(len(valid), a + 96)
            use = valid[a:b]
            info[k]["blocks"].append(
                dict(
                    start=a,
                    end=b,
                    n=int(use.sum()),
                    mae_sum=float(residual[a:b][use].sum()),
                    drift_sum=float(deviation[a:b][use].sum()),
                )
            )
    return info


def configure(trainer, dataset, rule):
    cfg = setup(trainer, dataset, "fixed", "window", rule["g"])
    cfg.cache_center = rule.get("center", "off")
    if rule["family"] in ("state", "ablation"):
        cfg.clock_mode = "state"
        cfg.state_rule = {k: v for k, v in rule.items() if k != "family"}
    else:
        cfg.history_stride = rule["h"]
    return cfg


def verify_injected(scene, arrays, inj):
    for k, original in [
        ("pos", scene.position),
        ("vel", scene.velocity),
        ("acc", scene.acceleration),
    ]:
        torch.testing.assert_close(
            arrays[k][inj], original[inj], rtol=0, atol=0, equal_nan=True
        )


@torch.no_grad()
def experiment(args):
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    trainer, original, initial = load(args.dataset)
    scene, start, split = window(original, initial, args.phase)
    meta = metadata(trainer, scene, start, args)
    meta.update(
        initial=initial, split=split, scene_sha=digest(scene), dt=scene.time_unit
    )
    for key in (
        "state_clock_v7.py",
        "protocol_v7.py",
        "benchmark_state_v7.py",
        "utils/utils.py",
    ):
        meta["source"][key] = sha(key)
    p = RISK["datasets"][args.dataset]["max_cache_age"]
    if args.phase == "cal":
        methods = pool(p)
    else:
        rec = json.loads(Path(args.calibration).read_text())
        assert (
            rec["meta"]["settings"]["dataset"] == args.dataset
            and rec["meta"]["settings"]["phase"] == "cal"
        )
        assert rec["meta"]["checkpoint"] == meta["checkpoint"]
        if args.interval:
            from interval_v7 import arms

            # Allow the archived calibration only with the exact V7 pre-extension pair.
            original = {
                **meta["source"],
                "models/depth.py": "fd714de5bed16309c21ea7b29c92cb3f7ecf7a5287d6607a6120be1f7334fbbc",
                "benchmark_state_v7.py": "ea431fd22754ccb6cb725faf8be08f26746e2ad6fb9616b198ff814ddb6175ab",
            }
            assert rec["meta"]["source"] in (original, meta["source"])
            meta["source"]["interval_v7.py"] = sha("interval_v7.py")
        else:
            assert rec["meta"]["source"] == meta["source"]
        assert rec["meta"]["split"] == split and rec["selection"] == select(rec)
        meta["calibration_sha"] = sha(args.calibration)
        methods = arms(rec) if args.interval else frozen(rec)
    if args.probe:
        assert args.phase == "cal"
        methods = {k: methods[k] for k in ["full", f"dual{p}_4", "state12_1.45"]}
        methods["every"] = dict(methods["state12_1.45"], g=1)
    cfg = configure(trainer, args.dataset, methods["full"])
    data = fresh_batch(trainer, scene)
    entry = _new_pedestrian_flags(data)
    inj = _observation_flags(data, cfg, entry)[0].bool()
    inj[: start + 1] = False
    meta["injected"] = int(inj.sum())
    meta["entry_count"] = int(entry[0, start + 1 :].sum())
    refs, paths, samples = {}, {}, []
    names = list(methods)
    for r in range(-args.warmup, args.rounds):
        i = (args.offset + r * 3) % len(names)
        order = names[i:] + names[:i]
        if r % 2:
            order.reverse()
        for k in order:
            configure(trainer, args.dataset, methods[k])
            with torch.inference_mode():
                tr, st, elapsed, arrays = run(trainer, scene, start)
            verify_injected(scene, arrays, inj)
            h, g = st["history_frames"], st["spatial_frames"]
            assert g[0] == start and set(g) <= set(h) and len(h) == len(set(h))
            path = dict(graph=g, history=h)
            if "state_decisions" in st:
                trace = st["state_decisions"]
                assert g == [t for t, a, *_ in trace if a == "joint"]
                assert h == [t for t, a, *_ in trace if a in ("joint", "history")]
                path["decisions"] = trace
            row = dict(method=k, round=r, seconds=elapsed, g=len(g), h=len(h))
            samples.append(row)
            if r >= 0:
                if k not in refs:
                    refs[k] = (tr.position.clone(), tr.mask_p.clone())
                    paths[k] = path
                else:
                    for x, y in zip(refs[k], (tr.position, tr.mask_p)):
                        torch.testing.assert_close(x, y, atol=0, rtol=0, equal_nan=True)
                    assert paths[k] == path
            print("RUN", r, k, round(elapsed, 5), len(g), len(h), flush=True)
    if args.probe:
        for x, y in zip(refs["full"], refs["every"]):
            torch.testing.assert_close(x, y, atol=0, rtol=0, equal_nan=True)
    result = dict(
        meta=meta,
        period=p,
        methods=methods,
        samples=samples,
        paths=paths,
        metrics=score(scene, start, refs),
    )
    if args.phase == "cal" and not args.probe:
        result["selection"] = select(result)
        print("SELECT", result["selection"], flush=True)
    with out.open("x") as f:
        f.write(json.dumps(result, allow_nan=False) + "\n")
    print("SAVED", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=tuple(RISK["datasets"]), required=True)
    parser.add_argument("--phase", choices=("cal", "eval", "whole"), required=True)
    parser.add_argument("--calibration")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--interval", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if args.interval and args.phase == "cal":
        parser.error("intervals reuse the fixed and dual calibration")
    if args.rounds < 1 or args.warmup < 0:
        parser.error("invalid rounds")
    experiment(args)
