from pathlib import Path
import ctypes
import copy
import functools
import os
import hashlib
import tempfile
import subprocess
import torch
import triton
from repair_v15 import Repair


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
    fn = ctypes.CDLL(str(dst)).obs_apply
    fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 7
    fn.restype = ctypes.c_int
    return fn


@torch.no_grad()
def pack_obs(g):
    m = copy.deepcopy(g).cpu().double().eval()
    assert len(m.gnn) == 1 and m.emb.out_features == 32
    v, a = m.encode_v, m.encode_a
    coeff = [
        m.emb(torch.cat((v.bias, a.bias, v.bias.new_tensor([0, 0, 1])))),
        m.emb.weight[:, :8] @ v.weight[:, 0],
        m.emb.weight[:, 8:16] @ a.weight[:, 0],
    ]
    for seq in (m.gnn[0].f_e, m.gnn[0].f_h):
        for index in (0, 2):
            coeff.extend([seq[index].weight.T, seq[index].bias])
    w = torch.cat([t.flatten() for t in coeff]).to(g.emb.weight)
    assert len(w) == (3 + 34 + 33 + 65 + 33) * 32
    return w, library()


def evaluate(p, v, a, obs, params, bundle):
    _, k, cos, r = params
    w, fn = bundle
    n = p.shape[1]
    m = obs.shape[1]
    assert (
        p.shape == (1, n, 2) and obs.shape == (1, m, 2) and k == 5 and w.numel() == 5376
    )
    assert all(
        t.is_contiguous() and t.is_cuda and t.dtype == torch.float32
        for t in (p, v, a, obs, w)
    )
    s = p.new_empty(n, 8)
    ids = torch.empty(n, k, dtype=torch.int32, device=p.device)
    b = max(32, triton.next_power_of_2(max(1, m)))
    # The original obstacle moment path did not store the selected IDs.
    from obs_select_v15 import select

    select[(n,)](p, v, a, obs, s, ids, m, b, cos, r * r, num_warps=1 if b <= 256 else 4)
    out = p.new_zeros(1, n, 32)
    rc = fn(
        n,
        *(t.data_ptr() for t in [p, obs, s, ids, w, out]),
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(str(rc))
    return out


class Both(Repair):
    def __init__(self, net, cfg, p, obs, mode):
        super().__init__(net, cfg, p, obs, mode)
        self.ob = cfg.obs_bundle

    def spatial(self, p, v, a, i, exact=None):
        if i:
            return evaluate(p, v, a, self.refs[1], self.tables[1], self.ob)
        return super().spatial(p, v, a, i, exact)
