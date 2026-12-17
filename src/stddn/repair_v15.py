"""Rebuild selected output rows of the actual two-layer graph at the current state."""

import ctypes
import functools
import hashlib
import subprocess
import tempfile
import os
from pathlib import Path
import torch
import triton
from chart_kernel import _moments
from kernel_v14 import _apply, _lift
from controls_v14 import FreeGraph

OPTIONS = {
    "guard": (2, 1.0),
    "self": (0, 1.0),
    "one": (1, 1.0),
    "phys": (2, -1.0),
    "half": (2, 0.5),
    "twice": (2, 2.0),
    "fused": (3, 0.0),
}


@functools.lru_cache(None)
def library():
    src = Path(__file__).with_suffix(".cu")
    arch = "sm_%d%d" % torch.cuda.get_device_capability()
    out = Path.home() / ".cache" / "stddn_v15"
    out.mkdir(exist_ok=True, parents=True)
    key = hashlib.sha256(src.read_bytes() + arch.encode()).hexdigest()[:20]
    dst = out / (key + ".so")
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=out) as d:
            tmp = Path(d) / "lib.so"
            subprocess.run(
                [
                    "nvcc",
                    "-std=c++17",
                    "-arch=" + arch,
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    "-O3",
                    str(src),
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            os.replace(tmp, dst)
    fn = ctypes.CDLL(str(dst)).apply
    fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_float] + [ctypes.c_void_p] * 12
    fn.restype = ctypes.c_int
    return fn


@torch.no_grad()
def pack(g):
    import copy

    model = copy.deepcopy(g).cpu().double().eval()
    d = model.emb.out_features
    assert d in (8, 16) and len(model.gnn) == 2
    v, a = model.encode_v, model.encode_a
    # The time embedding is [0,0,1] throughout the STDDN rollout.
    base = model.emb(torch.cat((v.bias, a.bias, v.bias.new_tensor([0, 0, 1]))))
    slopes = torch.stack(
        (
            model.emb.weight[:, :8] @ v.weight[:, 0],
            model.emb.weight[:, 8:16] @ a.weight[:, 0],
        ),
        1,
    )
    ws = [base, slopes.T]
    f = model.gnn[0]
    gate = (
        torch.cat([*f.f_e[0].weight[:, : 2 * d].split(d, 1), f.f_a[0].weight]) @ slopes
    )

    def append(seq):
        for m in (seq[0], seq[2]):
            ws.extend((m.weight.T, m.bias))

    for l in model.gnn:
        append(l.f_e)
        append(l.f_h)
    append(f.f_a)
    append(f.f_x)
    w = torch.cat([u.flatten() for u in ws])
    assert len(w) == 3 * d + 2 * (6 * d * d + 5 * d) + 2 * ((d + 1) * d + d + 1)
    return w.to(g.emb.weight), gate.to(g.emb.weight).contiguous(), library()


def geometry(p, v, a, params):
    _, k, c, r = params
    n = p.shape[1]
    assert k == 6 and p.shape == (1, n, 2)
    assert all(
        t.is_cuda
        and t.is_contiguous()
        and t.dtype == torch.float32
        and t.shape == p.shape
        for t in (p, v, a)
    )
    b = max(32, triton.next_power_of_2(n))
    s = p.new_empty(n, 8)
    ids = torch.empty(n, k, device=p.device, dtype=torch.int32)
    _moments[(n,)](
        p, v, a, p, s, ids, n, n, b, k, c, r * r, False, num_warps=1 if b <= 256 else 4
    )
    return s, ids


def apply(p, v, a, params, poly, bundle, variant, geo=None):
    s, ids = geometry(p, v, a, params) if geo is None else geo
    tab, c = poly[:2]
    w, gate, fn = bundle
    d = tab.size(2)
    n = len(s)
    assert (
        d in (8, 16)
        and gate.shape == (3 * d, 2)
        and w.dtype == torch.float32
        and w.is_contiguous()
    )
    assert tab.shape == (7, 51, d) and tab.is_contiguous() and c.shape == (7,)
    y = p.new_zeros(1, n, d) if variant == "fused" else p.new_empty(1, n, d)
    if variant != "fused":
        u = p.new_empty(n, 15)
        _lift[(n,)](p, v, s, ids, u, 6, num_warps=1)
        _apply[(n,)](s, u, tab, c, y, y, d, False, False, num_warps=1)
        if variant == "free":
            return y, None
    hop, thr = OPTIONS[variant]
    flags = ids.new_empty(4, n)
    h = p.new_empty(n, d)
    x = torch.empty_like(p)
    inputs = [p, v, a, s, ids, w, gate, flags, h, x, y]
    rc = fn(
        n,
        d,
        hop,
        thr,
        *(t.data_ptr() for t in inputs),
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError("CUDA error " + str(rc))
    return y, flags if hop != 3 else None


class Repair(FreeGraph):
    def __init__(self, net, cfg, p, obs, mode):
        super().__init__(net, cfg, p, obs, mode)
        self.poly = cfg.poly
        self.bundle = cfg.bundle

    def spatial(self, p, v, a, i, exact=None):
        if i:
            return super().spatial(p, v, a, i, exact)
        return apply(p, v, a, self.tables[0], self.poly, self.bundle, self.poly[2])[0]

    def advance(self, history, p, v, a, refresh):
        y = [self.spatial(p, v, a, i) for i in range(len(self.tables))]
        if self.direct:
            h = self.proxy(history.flatten(-2))
        else:
            estimate = self.proxy(history.flatten(-2))
            if refresh:
                net = self.net
                x = net.dropout1(net.relu1(net.history_encoder(history)))
                _, (last, _) = net.history_LSTM(x.flatten(0, 1))
                h = net.lstm_output(last.view(*history.shape[:2], -1))
                self.base.copy_(h - estimate)
            else:
                h = estimate + self.base
        return torch.cat(([h] + y if self.first else y + [h]), -1)
