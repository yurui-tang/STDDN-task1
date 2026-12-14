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
from single_frame import heading
from utils.utils import post_process


class CenteredSampler(FactoredSampler):
    """Apply exactly the STDDN personal-history transform on scheduled cache writes."""

    def __init__(self, diffusion, gate, stop, period):
        super().__init__(diffusion, refresh=gate)
        self.stop, self.period = stop, period

    def __call__(self, context, *args, **kwargs):
        from interval_v7 import history_position

        t = self.refresh.i
        if t in self.refresh.clock:
            h = history_position(
                context[4],
                context[0][..., 2:4],
                t,
                self.stop,
                self.period,
                0,
                self.refresh.dt,
            )
            context = (*context[:4], h, *context[5:])
        return super().__call__(context, *args, **kwargs)


class Refresh:
    def __init__(self, d, cfg, start, mode, period=24):
        active = d.mask_p.bool()
        rises = active.clone()
        rises[1:] &= ~active[:-1]
        cfg.clock_mode = mode
        cfg.clock_period = period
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
    weight = f"{a.dataset}_{a.weights}.pt"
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
        seed=a.seed,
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
                "single_frame.py",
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
    original_heading = model.get_heading_direction
    methods = ["full", "fixed", "budget", "approach"]
    if a.extended:
        methods += ["fixed4", "graph4", "graph24", "graph_budget", "heading_control"]
    if a.confirm:
        if not a.extended or a.weights != "multi300":
            raise ValueError("confirmation requires extended multi300")
        # Keep the full reference first and rotate the matched-budget comparisons.
        controls = ["fixed", "graph24", "graph_budget"]
        n = (a.seed - 777) % len(controls)
        methods = ["full"] + controls[n:] + controls[:n]
    if a.centered:
        if not a.confirm:
            raise ValueError("use --extended --confirm --weights multi300 for V7")
        report["files"]["interval_v7.py"] = sha("interval_v7.py")
        controls = ["fixed", "center", "graph24"]
        methods = ["full"] + controls[n:] + controls[:n]
        paired = {}
    if a.transport:
        from transport_v8 import restore

        assert a.centered
        proxy = restore(a.transport)
        report["files"]["transport_v8.py"] = sha("transport_v8.py")
        report["proxy"] = sha(a.transport)
        variants = ["fixed", "graph24", "delta", "plain"]
        methods = ["full"] + variants[n:] + variants[:n]
    if a.messages:
        assert a.transport
        report["files"]["message_v10.py"] = sha("message_v10.py")
        variants = [
            "fixed",
            "delta",
            "messages",
            "joint",
            "oracleh",
            "direct",
            "fixed4",
        ]
        n = ((a.seed - 777) * 3) % len(variants)
        methods = ["full"] + variants[n:] + variants[:n]
    if a.response:
        assert a.messages
        report["files"]["response_v11.py"] = sha("response_v11.py")
        variants = ["joint", "response", "zero"]
        n = (a.seed - 777) % 3
        methods = ["full"] + variants[n:] + variants[:n]
    for method in methods:
        model.get_heading_direction = (
            heading if a.extended and method != "heading_control" else original_heading
        )
        period = 4 if method in ("fixed4", "graph4") else 24
        clock = {
            "center": "fixed",
            "messages": "fixed",
            "response": "fixed",
            "zero": "fixed",
            "joint": "fixed",
            "oracleh": "fixed",
            "direct": "fixed",
            "delta": "fixed",
            "plain": "fixed",
            "fixed4": "fixed",
            "graph4": "fixed",
            "graph24": "fixed",
            "graph_budget": "budget",
        }.get(method, method)
        for warm in (True, False):
            stop = min(start + 6, d.num_frames) if warm else d.num_frames
            batch = snapshot(d, stop)
            torch.manual_seed(a.seed)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            gate = (
                None
                if method in ("full", "heading_control")
                else Refresh(batch, cfg, start, clock, period)
            )
            if method == "center":
                model.diffusion.sample = CenteredSampler(
                    model.diffusion, gate, stop, period
                )
            else:
                model.diffusion.sample = FactoredSampler(
                    model.diffusion,
                    refresh=gate,
                    fresh_history=method.startswith("graph") or method == "oracleh",
                )
            if method in ("messages", "joint", "oracleh", "direct", "zero"):
                model.diffusion.sample.receivers = True
            model.diffusion.sample.response = method == "response"
            model.diffusion.sample.zero = method == "zero"
            if method in ("delta", "plain", "joint", "direct", "zero", "response"):
                model.diffusion.sample.proxy = proxy
                model.diffusion.sample.plain = method in ("plain", "direct")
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
            if method == "heading_control":
                assert torch.equal(ref_mask, mask) and torch.equal(
                    filled[valid], ref[valid]
                )
            err = (filled - d.position).norm(dim=-1)[valid]
            shift = (filled - ref).norm(dim=-1)[valid]
            row = dict(
                p50=float(err.median()),
                p95=float(err.quantile(0.95)),
                p95_shift=float(shift.quantile(0.95)),
                scored_mask_changes=int((mask[valid] != ref_mask[valid]).sum()),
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
            if a.centered:
                paired[method] = (mask, filled)
            report["samples"].append(row)
            if not a.centered:
                out.write_text(json.dumps(report, allow_nan=False) + "\n")
    if a.centered:
        assert len(paired) == len(methods)
        common = valid.clone()
        for mask, _ in paired.values():
            common &= mask
        assert common.any()
        for row in report["samples"]:
            _, filled = paired[row["method"]]
            row.update(
                common_n=int(common.sum()),
                common_mae=float((filled - d.position).norm(dim=-1)[common].mean()),
                common_shift=float((filled - ref).norm(dim=-1)[common].mean()),
            )
        report["rng_verified"] = True
        with out.open("x") as f:
            f.write(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["gc", "ucy"])
    p.add_argument("--out", required=True)
    p.add_argument("--weights", choices=["pilot150", "multi300"], default="pilot150")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--centered", action="store_true")
    p.add_argument("--messages", action="store_true")
    p.add_argument("--response", action="store_true")
    p.add_argument("--transport")
    main(p.parse_args())
