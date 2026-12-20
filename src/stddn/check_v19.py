"""Post hoc local identities, never used to select weights, schedules or observations."""
from pathlib import Path
import sys, json
import torch
from torch.nn import functional as F
from benchmark_clock_v6 import load, sha
from benchmark_topology import execute
from factors_v18 import prepare, Collector, from_file
from learn_v18 import response
from quotient_v19 import block, compile_heads
from transport_v8 import restore


def pair_stats(x, y):
    x, y = x.double(), y.double()

    def dot(a, b):
        return (a * b).sum(-1).mean()

    a, b, c = dot(x, x), dot(y, y), dot(x, y)
    m = dot(x - y, x - y)
    gap = abs(m - (a + b - 2 * c))
    assert gap < 1e-11 and b > 0
    return dict(
        current=float(a),
        anchor=float(b),
        cross=float(c),
        corrected=float(m),
        identity=float(gap),
        gain=float(1 - m / a),
        best_scalar=float(c / b),
    )


@torch.inference_mode()
def study(tr, scene, start, key, root, models):
    cfg = tr.model.config
    net = tr.model.pre_model
    off, wh = block(net)
    wo = net.decode_ped1.weight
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
    time = torch.arange(length, device=log.device)
    anchor = (time - (time + start) % 8).clamp_min(0)
    good = active.clone()
    for j in range(1, 8):
        good &= (time[:, None] - anchor[:, None] < j) | active.roll(j, 0)
    ii, jj = (good & pred & (time > anchor)[:, None]).nonzero(as_tuple=True)
    lag = ii - anchor[ii]
    assert len(ii) > 100
    row = log[ii, jj]
    ref = log[anchor[ii], jj]
    x = row[:, 2:50]
    a = row[:, 50:52]
    ctx = row[:, 52:]
    w = wh.size(1)
    h = ctx[:, off : off + w]
    h0 = ref[:, 52 + off : 52 + off + w]
    q = h @ wh.T
    q0 = h0 @ wh.T
    emb = net.relu(net.input_embedding_layer_spatial(a))
    tm = a.new_zeros(len(a), 3)
    tm[:, 2] = 1
    inp = torch.cat([ctx, emb, tm], 1)
    z = net.concat_ped1(inp)
    y = net.decode_ped1(net.relu2(z))
    _, compact = compile_heads(net)

    def small(u):
        return net.decode_ped1(
            net.relu2(compact(torch.cat([inp[:, :off], u, inp[:, off + w :]], 1)))
        )

    def large(u):
        return net.decode_ped1(
            net.relu2(
                net.concat_ped1(torch.cat([inp[:, :off], u, inp[:, off + w :]], 1))
            )
        )

    fold_error = float((small(q) - y).abs().max())
    # A deterministic perturbation in ker(W_h). Its norm is one per row.
    u = torch.linalg.svd(wh.double(), full_matrices=True).Vh[-1].float()
    null_error = float((large(h + u) - y).abs().max())
    assert max(fold_error, null_error) < 1e-4
    result = {}
    for k, model in models.items():
        compressed = k in ("orbit", "thin", "fold")
        e = model(x) - (q if compressed else h)
        er = model(ref[:, 2:50]) - (q0 if compressed else h0)
        dq = e - er if compressed else (e - er) @ wh.T
        diff = small(q + dq) - y if compressed else large(h + e - er) - y
        formula = (
            F.linear(F.relu(z + dq) - F.relu(z), wo)
            if compressed
            else response(z, e - er, wh, wo)
        )
        error = float((diff - formula).abs().max())
        assert error < 1e-4
        # ReLU is coordinatewise 1-Lipschitz even when a unit switches.
        bound = F.linear(dq.abs(), wo.abs())
        assert float((formula.abs() - bound).max()) < 1e-5
        ep, erp = (e, er) if compressed else (e @ wh.T, er @ wh.T)
        groups = []
        for j in range(8):
            use = lag == j if j else lag > 0
            out = pair_stats(ep[use], erp[use])
            out.update(
                lag=j,
                n=int(use.sum()),
                force_mse=float(formula[use].double().square().sum(-1).mean()),
                flips=int(((z[use] > 0) != ((z + dq)[use] > 0)).any(-1).sum()),
            )
            groups.append(out)
        result[k] = dict(max_formula_error=error, lags=groups)
    note = dict(
        record=key,
        start=start,
        points=len(ii),
        eligible=int(pred.sum()),
        width=w,
        visible=wh.size(0),
        rank=int(torch.linalg.matrix_rank(wh.double())),
        null_error=null_error,
        fold_error=fold_error,
        methods=result,
        script=sha("check_v19.py"),
    )
    with (root / "diag" / (key + ".json")).open("x") as f:
        json.dump(note, f, allow_nan=False, indent=1)
    print("PASS", key, len(ii), fold_error, null_error, flush=True)
    cfg.v18_log = None


if __name__ == "__main__":
    d, root = sys.argv[1], Path(sys.argv[2])
    torch.set_num_threads(1)
    (root / "diag").mkdir(exist_ok=True)
    tr, scene, start = load(d)
    cfg, net = prepare(tr)
    tr.injection = "window"
    cfg.spatial_cls = Collector
    cfg.proxy = None
    mods = {"base": restore("records/" + d + "_830.pt")}
    for k in "feature force impulse plain thin wide orbit fold".split():
        s = 1801 if k in ("feature", "force", "impulse") else 1901
        mods[k] = restore(root / "weights" / f"{d}_{k}_{s}.pt")
    for key in [d] + sys.argv[3:]:
        if (root / "diag" / (key + ".json")).exists():
            continue
        if key != d:
            scene, start = from_file(tr, root / "external" / (key + ".npy"))
        study(tr, scene, start, key, root, mods)
