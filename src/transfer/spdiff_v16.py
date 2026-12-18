"""Paired SPDiff rollouts. Run in the frozen upstream tree with this directory in PYTHONPATH."""

import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch, yaml

sys.path.insert(0, str(Path.cwd()))
from easydict import EasyDict
from probe_spdiff import get_data, context, sha
from models.autoencoder import AutoEncoder
from spdiff_cache import FactoredSampler
from single_frame import heading
from rollout_spdiff import snapshot
from utils.utils import post_process
from spatial_v16 import Spatial


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["gc", "ucy"])
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--temporal", action="store_true")
    args = p.parse_args()
    ds, seed, out = args.dataset, args.seed, args.out
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfgfile = f"configs/{ds}.yaml"
    cfg = EasyDict(yaml.safe_load(Path(cfgfile).read_text()))
    cfg.device = "cuda"
    val = yaml.safe_load(Path(cfg.data_config).read_text())["valid"][0]
    wt = f"{ds}_multi300.pt"
    model = AutoEncoder(cfg).cuda()
    model.load_state_dict(
        torch.load(wt, map_location="cuda", weights_only=True)["state"]
    )
    model.eval()
    d = get_data(cfg, val)
    d.time_unit = d.meta_data["time_unit"]
    start = cfg.skip_frames
    stop = min(d.num_frames, start + 32) if args.pilot else d.num_frames
    net = model.diffusion.net
    model.get_heading_direction = heading
    nets = [net.egnn] + ([net.egnn_obs] if ds == "gc" else [])
    variants = {"dense": [n.forward for n in nets]}
    for method in ["gather", "shared"]:
        variants[method] = [
            Spatial(n, method == "shared", j > 0) for j, n in enumerate(nets)
        ]
    steps = cfg.diffusion_steps
    meta = dict(
        dataset=ds,
        seed=seed,
        pilot=args.pilot,
        start=start,
        stop=stop,
        steps=steps,
        shape=list(d.position.shape),
        width=cfg.egnn_hid_dim,
        source=val,
        weights=sha(wt),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        dtype=str(d.position.dtype),
        checks=[],
        files={
            str(f): sha(f)
            for f in [
                cfgfile,
                val,
                "models/egnn.py",
                "models/autoencoder.py",
                "models/diffusion.py",
                "data/data.py",
                "spdiff_cache.py",
                "single_frame.py",
                "probe_spdiff.py",
                "rollout_spdiff.py",
            ]
        },
    )
    beta = (
        model.diffusion.var_sched.betas[1:]
        .reshape(-1, 1, 1)
        .expand(steps, d.position.size(1), 1)
    )
    emb = torch.cat((beta, beta.sin(), beta.cos()), -1)
    for frame in [start, (start + stop) // 2, stop - 1]:
        c = context(d, [frame])
        for j, sel in enumerate([(0, 1, 3), (0, 5, 7, 6)][: len(nets)]):
            xs = [c[i].expand(steps, *c[i].shape[1:]) for i in sel]
            z = variants["dense"][j](xs, emb)
            for method in ["gather", "shared"]:
                y = variants[method][j](xs, emb)
                torch.testing.assert_close(z, y, rtol=2e-5, atol=2e-5, equal_nan=True)
                meta["checks"].append(
                    dict(
                        frame=frame,
                        branch=j,
                        method=method,
                        finite=int(z.isfinite().sum()),
                        max_abs=float((z - y).abs().nan_to_num().max()),
                    )
                )
    if args.temporal:
        from importlib.util import module_from_spec, spec_from_file_location
        from transport_v8 import restore

        path = Path(__file__).with_name("spdiff_cache.py")
        spec = spec_from_file_location("history_v16", path)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        proxy = restore(ds + "_t.pt")
        meta.update(
            proxy=sha(ds + "_t.pt"),
            adapter=sha(path),
            period=8,
            transport=sha("transport_v8.py"),
        )
        variants.pop("shared")
        variants["history8"] = variants["gather"]
    names = list(variants)
    rot = (seed - (911 if args.temporal else 901)) % 3
    order = names[rot:] + names[:rot]
    meta["order"] = order
    meta["runs"] = {}
    data = {}
    rngs = []
    mask = d.mask_p_pred[:stop].bool().clone()
    mask[: start + 1] = False
    for warm in [True, False]:
        for method in order:
            for n, fn in zip(nets, variants[method]):
                n.forward = fn
            batch = snapshot(d, start + 7 if warm else stop)
            sampler = mod.FactoredSampler if args.temporal else FactoredSampler
            model.diffusion.sample = sampler(model.diffusion)
            if method == "history8":
                model.diffusion.sample.history_period = 8
                model.diffusion.sample.proxy = proxy
            torch.manual_seed(seed)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            t = time.perf_counter()
            ev1.record()
            pred, _, _ = model.generate_multistep_geo(
                batch, t_start=start, load_model=False
            )
            ev2.record()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t
            peak = torch.cuda.max_memory_allocated() - before
            if not warm:
                if method == "history8":
                    assert model.diffusion.sample.history_step == stop - start
                    meta["lstm_calls"] = (stop - start + 7) // 8
                rngs.append((torch.get_rng_state(), torch.cuda.get_rng_state()))
                valid = pred.mask_p[:stop].bool()
                x = pred.position[:stop]
                assert torch.isfinite(x[valid]).all()
                filled = post_process(d, x.clone(), valid, mask)
                assert torch.isfinite(filled[mask]).all()
                data[method] = filled[mask].cpu().numpy()
                data[method + "_mask"] = valid.cpu().numpy()
                meta["runs"][method] = dict(
                    seconds=elapsed,
                    event_ms=ev1.elapsed_time(ev2),
                    peak_delta=peak,
                    mae_m=float((filled - d.position[:stop]).norm(dim=-1)[mask].mean()),
                )
                print(ds, seed, method, meta["runs"][method], flush=True)
                del filled, valid, x
            del pred, batch, _
    assert all(torch.equal(x, y) for pair in rngs[1:] for x, y in zip(pair, rngs[0]))
    meta["paired"] = True
    data["truth"] = d.position[:stop][mask].cpu().numpy()
    data["index"] = mask.nonzero().cpu().numpy()
    for key, row in meta["runs"].items():
        shift = np.linalg.norm(data[key] - data["dense"], axis=-1)
        row.update(
            mean_m=float(shift.mean()),
            max_m=float(shift.max()),
            mask_diff=int((data[key + "_mask"] != data["dense_mask"]).sum()),
            points=len(shift),
        )
    print("RESULT", meta["runs"], flush=True)
    np.savez_compressed(out.with_suffix(".npz"), **data)
    out.write_text(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
