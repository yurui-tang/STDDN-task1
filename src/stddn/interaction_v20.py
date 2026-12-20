"""Frozen-state 2x2 experiment. Tests decoder nonadditivity separately from trajectory feedback."""
import sys, json
from pathlib import Path
import torch
from torch.nn import functional as F
from factors_v18 import Collector, prepare
from benchmark_clock_v6 import load, sha
from benchmark_topology import execute
from transport_v8 import restore
from quotient_v19 import block


@torch.inference_mode()
def main(root, d):
    tr, scene, start = load(d)
    cfg, net = prepare(tr)
    tr.injection = "window"
    cfg.spatial_cls = Collector
    cfg.proxy = None
    length = len(scene.position) - start
    n = scene.position.size(1)
    cfg.v18_log = torch.full(
        (length, n, 52 + cfg.context_dim), float("nan"), device="cuda"
    )
    res, _, _, _ = execute(tr, scene, start, "retain_8", 8)
    log = cfg.v18_log
    torch.testing.assert_close(
        log[:, :, :2], res.position[start:], equal_nan=True, rtol=0, atol=0
    )
    active = log.isfinite().all(-1)
    pred = active & scene.mask_p_pred[start:].bool()
    t = torch.arange(length, device=log.device)
    anc = (t - (t + start) % 8).clamp_min(0)
    good = active.clone()
    for j in range(1, 8):
        good &= (t[:, None] - anc[:, None] < j) | active.roll(j, 0)
    i, j = (good & pred & (t > anc)[:, None]).nonzero(as_tuple=True)
    now, old = log[i, j], log[anc[i], j]
    model = restore("records/" + d + "_830.pt")
    off, wh = block(net)
    w = wh.size(1)
    # The decoder's own acceleration input and time stay fixed in all four interventions.
    a = now[:, 50:52]
    tm = a.new_zeros(len(a), 3)
    tm[:, 2] = 1
    z = net.concat_ped1(
        torch.cat([old[:, 52:], net.relu(net.input_embedding_layer_spatial(a)), tm], 1)
    ).double()
    spatial = now[:, 52:] - old[:, 52:]
    spatial[:, off : off + w] = 0
    u = spatial.double() @ net.concat_ped1.weight[:, : cfg.context_dim].double().T
    v = (model(now[:, 2:50]) - model(old[:, 2:50])).double() @ wh.double().T
    g = (
        now[:, 52 + off : 52 + off + w] - old[:, 52 + off : 52 + off + w]
    ).double() @ wh.double().T
    wo = net.decode_ped1.weight.double()
    nodes = torch.stack([z, z + u, z + v, z + u + v])
    activation = nodes.relu()
    mixed = activation[3] - activation[2] - activation[1] + activation[0]
    flip = (nodes.max(0).values > 0) & (nodes.min(0).values < 0)
    assert (mixed.abs()[~flip] < 1e-12).all()
    # For one ReLU the cross difference is an interval overlap length (up to its sign).
    lo = torch.minimum(torch.zeros_like(u), -u)
    hi = torch.maximum(torch.zeros_like(u), -u)
    # difference in the u-increment between preactivations z and z+v
    length = (
        torch.minimum(hi, torch.maximum(z, z + v))
        - torch.maximum(lo, torch.minimum(z, z + v))
    ).relu()
    identity = (mixed - torch.sign(u * v) * length).abs().max()
    assert (
        identity < 1e-12 and (length <= torch.minimum(u.abs(), v.abs()) + 1e-12).all()
    )
    y = F.linear(activation, wo)
    truth = F.linear((z + u + g).relu(), wo)
    force = y[3] - y[2] - y[1] + y[0]
    upper = F.linear(length, wo.abs())
    assert (force.abs() <= upper + 1e-12).all()

    def norm(x):
        return x.norm(dim=-1)

    def rms(x):
        return float(norm(x).square().mean().sqrt())

    # Norms can be nonadditive even when the vector cross term vanishes.
    gap = (
        norm(y[1] - truth)
        + norm(y[2] - truth)
        - norm(y[0] - truth)
        - norm(y[3] - truth)
    )
    noflip = ~flip.any(-1)
    nz = norm(force) > 1e-10
    note = dict(
        scene=d,
        points=len(i),
        units=z.size(1),
        overlap_units=int((length > 1e-12).sum()),
        overlap_points=int(flip.any(-1).sum()),
        nonzero_points=int(nz.sum()),
        no_flip_points=int(noflip.sum()),
        nonlinear_norm_without_flip=int(((gap.abs() > 1e-10) & noflip).sum()),
        max_identity=float(identity),
        mixed_rms=rms(force),
        spatial_rms=rms(y[1] - y[0]),
        history_rms=rms(y[2] - y[0]),
        joint_rms=rms(y[3] - y[0]),
        local_error=[rms(e - truth) for e in y],
        script=sha("interaction_v20.py"),
    )
    path = root / "mix"
    path.mkdir(exist_ok=True)
    assert not (path / (d + ".json")).exists()
    (path / (d + ".json")).write_text(json.dumps(note, indent=2, allow_nan=False))
    import numpy as np

    np.savez_compressed(
        path / (d + ".npz"),
        row=i.cpu().numpy(),
        column=j.cpu().numpy(),
        z=z.cpu().numpy(),
        u=u.cpu().numpy(),
        v=v.cpu().numpy(),
        g=g.cpu().numpy(),
        wo=wo.cpu().numpy(),
    )
    print("MIX", note, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(Path(sys.argv[1]), sys.argv[2])
