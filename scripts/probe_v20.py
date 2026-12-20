"""Offline counterfactuals. These retrospective teacher probes are NOT inference inputs."""
import sys, io, tarfile, hashlib
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from audit_v20 import DEV, read, dump


class Config(dict):
    pass


def load_weights(raw, archive, d):
    def get(file, want):
        buf = archive.extractfile(file).read()
        assert hashlib.sha256(buf).hexdigest() == want
        globals_ = [
            (Config, "easydict.EasyDict"),
            np.core.multiarray.scalar,
            np.dtype,
        ] + [type(np.dtype(t)) for t in (np.float64, np.float32, np.int64)]
        with torch.serialization.safe_globals(globals_):
            return torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)

    check = read(raw / "collect" / (d + ".json"))
    ck = get(f"experiments/{d}_10/train/best_model.pth", check["teacher"])[
        "model_state_dict"
    ]
    s = {k[len("pre_model.") :]: v for k, v in ck.items() if k.startswith("pre_model.")}
    lstm = nn.LSTM(
        s["history_encoder.weight"].size(0),
        s["history_LSTM.weight_hh_l0"].size(1),
        batch_first=True,
    )
    lstm.load_state_dict(
        {k.split(".", 1)[1]: v for k, v in s.items() if k.startswith("history_LSTM.")}
    )
    lstm.eval()

    def linear(x, key):
        return F.linear(x, s[key + ".weight"], s[key + ".bias"])

    def teacher(x):
        h = F.relu(linear(x, "history_encoder"))
        z = lstm(h)[1][0][0]
        return linear(z, "lstm_output")

    src = read(raw / "weights" / f"{d}_feature_1801.json")["initial"]
    weights = {"base": get(f"src/stddn/records/{d}_830.pt", src)}
    for key in ["fold", "orbit", "thin", "wide", "plain", "lift"]:
        path = raw / "weights" / f"{d}_{key}_1901.pt"
        if path.exists():
            weights[key] = torch.load(path, map_location="cpu", weights_only=True)
    cols = s["lstm_output.weight"].size(0)
    off = (
        0
        if d in ("gc", "hotel")
        else s["concat_ped1.weight"].size(1)
        - 3
        - s["input_embedding_layer_spatial.weight"].size(0)
        - cols
    )
    wh = s["concat_ped1.weight"][:, off : off + cols].contiguous()
    return teacher, s, wh, weights


def predict(x, w):
    y = F.silu(F.linear(x.flatten(-2), w["0.weight"], w["0.bias"]))
    y = F.silu(F.linear(y, w["2.weight"], w["2.bias"]))
    return F.linear(y, w["4.weight"], w["4.bias"])


def window(trace):
    # Reconstruct two histories seven ticks apart *retrospectively* on valid live runs.
    # v_t and a_t follow from p_t,p_(t+1),p_(t+2); rounding makes this a separate probe.
    p = torch.from_numpy(trace["live"]).double()
    use = torch.from_numpy(trace["valid"]) & p.isfinite().all(-1)
    i, j = use.unfold(0, 17, 1).all(-1).nonzero(as_tuple=True)
    select = torch.linspace(0, len(i) - 1, min(len(i), 2048)).long()
    i = i[select]
    j = j[select]
    p = p[i[:, None] + torch.arange(17), j[:, None]]
    v = p.diff(dim=1) / 0.08
    a = v.diff(dim=1) / 0.08
    x = torch.stack([p[:, :15], v[:, :15], a], dim=2)
    assert x.isfinite().all() and len(x) > 100
    return x


@torch.inference_mode()
def probe(raw, archive, d):
    teacher, s, wh, weights = load_weights(raw, archive, d)
    # Check the extracted history block against actual LSTM states, not a hand-picked direction.
    z, idx = torch.load(
        raw / "collect" / (d + ".pt"), map_location="cpu", weights_only=True
    )[0]
    off = 0 if d in ("gc", "hotel") else z.size(-1) - 50 - wh.size(1)
    err = (
        (
            teacher(z[:512, :48].view(-1, 8, 6))
            - z[:512, 50 + off : 50 + off + wh.size(1)]
        )
        .abs()
        .max()
        .item()
    )
    # CPU vs CUDA is a cross-runtime alignment check, NOT the exact algebra test.
    rel = float(
        (
            teacher(z[:512, :48].view(-1, 8, 6))
            - z[:512, 50 + off : 50 + off + wh.size(1)]
        ).norm()
        / z[:512, 50 + off : 50 + off + wh.size(1)].norm()
    )
    assert rel < 1e-3
    a = s["lstm_output.weight"].double()
    wo = s["decode_ped1.weight"].double()
    q = wh.double() @ a
    sv = torch.linalg.svdvals(q)
    assert torch.linalg.matrix_rank(q) == q.size(0)
    assert wo.norm(dim=0).min() > 0
    # Distinguish kernel directions, the least observable nonzero direction, and generic perturbations.
    U, S, V = torch.linalg.svd(q, full_matrices=True)
    assert float((q @ V[-1]).norm()) < 1e-10
    null = dict(
        scene=d,
        hidden=a.size(1),
        output=a.size(0),
        rank=q.size(0),
        sigma_max=float(sv[0]),
        sigma_min=float(sv[-1]),
        min_output_norm=float(wo.norm(dim=0).min()),
        teacher_max_abs=err,
        teacher_relative=rel,
        zero=float((q @ V[-1]).norm()),
    )
    with np.load(raw / "main" / (d + "_0.npz")) as z:
        x = window(z)
    out = []
    for shift in (False, True):
        for angle in (0, 90, 180, 270):
            center = x[:, 0, 0].clone()
            b = x.clone()
            b[:, :, 0] -= center[:, None]
            theta = np.deg2rad(angle)
            b = b @ b.new_tensor(
                [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
            )
            b[:, :, 0] += center[:, None] + (
                b.new_tensor([5.0, -5.0]) if shift else 0.0
            )
            xx = torch.stack([b[:, :8], b[:, 7:]], 1).reshape(-1, 8, 6).float()
            t = teacher(xx) @ wh.T
            target = t[1::2] - t[::2]
            vals = {}
            for kind, w in weights.items():
                p = predict(xx, w)
                p = p if p.size(-1) == wh.size(0) else p @ wh.T
                estimate = p[1::2] - p[::2]
                vals[kind] = estimate
                mse = float((estimate - target).double().square().sum(1).mean())
                out.append(
                    dict(
                        scene=d,
                        shift_m=5 if shift else 0,
                        rotation_deg=angle,
                        method=kind,
                        n=len(x),
                        mse=mse,
                        teacher_energy=float(target.double().square().sum(1).mean()),
                    )
                )
            if "lift" in vals:
                g = float((vals["wide"] - vals["lift"]).abs().max())
                assert g < 1e-4
                null["lift_max_abs"] = max(g, null.get("lift_max_abs", 0.0))
    null.setdefault("lift_max_abs", None)
    return null, out


if __name__ == "__main__":
    torch.set_num_threads(4)
    raw, assets, out = map(Path, sys.argv[1:4])
    out.mkdir(exist_ok=True, parents=True)
    sv = []
    rows = []
    with tarfile.open(assets, "r:gz") as archive:
        for d in sys.argv[4:] or DEV:
            note, sweep = probe(raw, archive, d)
            print("CHECKED", note, flush=True)
            sv.append(note)
            rows.extend(sweep)
    dump(out, "counterfactual", rows)
    dump(out, "rank", sv)
