"""Matched live states and nonlinear error audit. No fitting or selection."""

import json, sys, torch, numpy as np
from pathlib import Path
from benchmark_clock_v6 import load, sha
from benchmark_topology import execute
from factors_v18 import prepare, from_file
from transport_v8 import restore
from quotient_v19 import block


@torch.inference_mode()
def run(root,protocol,methods):
    tr, _, _ = load("eth")
    cfg, net = prepare(tr)
    tr.injection = protocol
    cfg.proxy = None
    late = root / "final"
    dest = late / ("gates_"+protocol)
    dest.mkdir(exist_ok=True)
    paths = {
        k: late / "weights" / f"eth_{k}_1901.pt" for k in ["pool", "birth", *methods]
    }
    paths["base"] = Path("records/eth_830.pt")
    models = {k: restore(p) for k, p in paths.items()}
    off, wh = block(net)
    width = wh.size(1)
    from learn_v18 import setup
    _,_,train_z,_,b,_=setup('eth',root,net)
    gates=(train_z>0).double()
    B=b.double()
    K=(gates.T@gates/len(gates))*(B.T@B)
    for name in json.loads((late / "external/test.json").read_text()):
        file = dest / (name + ".json")
        if file.exists():
            continue
        scene, start = from_file(tr, late / "external" / (name + ".npy"))
        end, n = scene.position.shape[:2]
        length = end - start
        cfg.v18_log = torch.full(
            (length, n, 52 + cfg.context_dim), float("nan"), device="cuda"
        )
        # Hook the actual live encoder: the accelerated spatial kernel is not bitwise identical.
        cursor = torch.zeros(1, device="cuda", dtype=torch.long)
        encode = net.encode_cached_context

        def observed(a, beta, ctx, **options):
            rep = encode(a, beta, ctx, **options)
            packed = torch.cat([ctx[0][..., :2], ctx[4].flatten(-2), a, rep[-1]], -1)
            cfg.v18_log.index_copy_(0, cursor, packed)
            cursor.add_(1)
            return rep

        try:
            net.encode_cached_context = observed
            res, _, _, _ = execute(tr, scene, start, "live", 8)
            assert int(cursor) == length
        finally:
            net.encode_cached_context = encode
        log = cfg.v18_log
        trace = late / ("test_"+protocol+"1901") / (name + "_0.npz")
        with np.load(trace) as z:
            assert np.array_equal(
                log[:, :, :2].cpu().numpy(), z["live"][start:], equal_nan=True
            )
        seen = log[:, :, :2].isfinite().all(-1)
        t, i = seen.nonzero(as_tuple=True)
        r = t - (t + start) % 8
        ok = (r >= 7) & (t > r)
        t, i, r = t[ok], i[ok], r[ok]
        now = log[t, i]
        old = log[r, i]
        h = seen[t[:, None] + torch.arange(-7, 1, device="cuda"), i[:, None]]
        assert not (h.all(1) & ~seen[r, i]).any()
        a = now[:, 50:52]
        tm = a.new_zeros(len(a), 3)
        tm[:, 2] = 1
        z = net.concat_ped1(
            torch.cat(
                [now[:, 52:], net.relu(net.input_embedding_layer_spatial(a)), tm], 1
            )
        )
        truth = net.decode_ped1(net.relu2(z))
        delta = (
            now[:, 52 + off : 52 + off + width] - old[:, 52 + off : 52 + off + width]
        ) @ wh.T
        hr=seen[r[:,None]+torch.arange(-7,1,device="cuda"),i[:,None]]
        payload=dict(t=t+start,i=i,r=r+start,h=h,hr=hr,z=z,K=K,B=B,truth=truth)
        for k, m in models.items():
            approx = m(now[:, 2:50]) - m(old[:, 2:50])
            approx = approx @ wh.T if k == "base" else approx
            dq = approx - delta
            pred = net.decode_ped1(net.relu2(z + dq))
            assert pred.isfinite().all() and dq.isfinite().all()
            payload[k] = pred
            payload[k + "_dq"] = dq
        np.savez_compressed(
            file.with_suffix(".npz"), **{k: v.cpu().numpy() for k, v in payload.items()}
        )
        note = dict(
            clip=name,
            start=start,
            n=len(t),
            trace=sha(trace),
            script=sha("gates_v22.py"),
            weights={k: sha(p) for k, p in paths.items()},
        )
        file.write_text(json.dumps(note, indent=2))
        print("CHECK", name, len(t), flush=True)
        cfg.v18_log = None


if __name__ == "__main__":
    torch.set_num_threads(2)
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
