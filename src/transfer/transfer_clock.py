"""Apply STDDN's controller, without changing its windows or approach threshold, to SPDiff."""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from easydict import EasyDict
from models.autoencoder import AutoEncoder
from probe_spdiff import get_data, sha
from refresh_clock import InteractionClock, make_clock
from rollout_spdiff import snapshot
from spdiff_cache import FactoredSampler
from utils.utils import post_process


class Refresh:
    def __init__(self, d, cfg, start, mode):
        active = d.mask_p.bool()
        rises = active.clone()
        rises[1:] &= ~active[:-1]
        cfg.clock_mode = mode
        cfg.clock_period = 24
        cfg.approach_distance = 1.0
        self.clock = (
            InteractionClock(cfg, rises[None], start, d.num_frames)
            if mode == "approach"
            else make_clock(cfg, rises[None], start, d.num_frames)
        )
        self.i = start
        self.dt = d.time_unit
        self.frames = []

    def __call__(self, state):
        t = self.i
        self.i += 1
        fire = (
            self.clock.due(t, state[..., :2], state[..., 2:4], self.dt)
            if isinstance(self.clock, InteractionClock)
            else (t in self.clock)
        )
        if fire:
            self.frames.append(t)
        return fire


@torch.no_grad()
def main(a):
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    cfg = EasyDict(yaml.safe_load(Path("configs/" + a.dataset + ".yaml").read_text()))
    cfg.device = "cuda"
    torch.set_num_threads(4)
    val = yaml.safe_load(Path(cfg.data_config).read_text())["valid"][0]
    weight = f"{a.dataset}_pilot150.pt"
    model = AutoEncoder(cfg).cuda()
    model.load_state_dict(
        torch.load(weight, map_location="cuda", weights_only=True)["state"]
    )
    model.eval()
    d = get_data(cfg, val)
    d.time_unit = d.meta_data["time_unit"]
    start = cfg.skip_frames
    report = dict(
        args=vars(a),
        seed=777,
        start=start,
        steps=cfg.diffusion_steps,
        shape=list(d.position.shape),
        checkpoint=sha(weight),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        files={
            p: sha(p)
            for p in [
                "models/autoencoder.py",
                "models/diffusion.py",
                "models/egnn.py",
                "data/data.py",
                val,
                "spdiff_cache.py",
                "rollout_spdiff.py",
                "probe_spdiff.py",
                "refresh_clock.py",
                "transfer_clock.py",
                f"configs/{a.dataset}.yaml",
            ]
        },
        samples=[],
    )
    valid = d.mask_p_pred.bool().clone()
    valid[: start + 1] = False
    # Discard the short warm-up. Include the arrival stream conversion and clock construction in each timed pass.
    for method in ("full", "fixed", "budget", "approach"):
        for warm in (True, False):
            stop = min(start + 6, d.num_frames) if warm else d.num_frames
            batch = snapshot(d, stop)
            torch.manual_seed(777)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            gate = None if method == "full" else Refresh(batch, cfg, start, method)
            model.diffusion.sample = FactoredSampler(model.diffusion, refresh=gate)
            pred, _, _ = model.generate_multistep_geo(
                batch, t_start=start, load_model=False
            )
            torch.cuda.synchronize()
            wall = time.perf_counter() - begin
            if warm:
                continue
            if gate is not None:
                assert gate.i == stop
            mask = pred.mask_p.bool()
            assert torch.isfinite(pred.position[mask]).all()
            filled = post_process(d, pred.position.clone(), mask, valid)
            assert torch.isfinite(filled[valid]).all()
            if method == "full":
                ref = filled
                ref_mask = mask
                cpu = torch.get_rng_state()
                gpu = torch.cuda.get_rng_state()
            assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(
                gpu, torch.cuda.get_rng_state()
            )
            row = dict(
                method=method,
                seconds=wall,
                scored=int(valid.sum()),
                coverage=float(mask[valid].float().mean()),
                calls=stop - start if gate is None else len(gate.frames),
                mae=float((filled - d.position).norm(dim=-1)[valid].mean()),
                mean_shift=float((filled - ref).norm(dim=-1)[valid].mean()),
                mask_changes=int((mask != ref_mask).sum()),
            )
            print("TRANSFER", row, flush=True)
            if gate is not None:
                row["refresh_frames"] = gate.frames
            report["samples"].append(row)
            out.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["gc", "ucy"])
    p.add_argument("--out", required=True)
    main(p.parse_args())
