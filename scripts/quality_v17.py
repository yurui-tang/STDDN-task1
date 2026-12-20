"""Offline distribution metrics and trajectory series. No GPU timings are taken here."""

import argparse
import sys
import hashlib
from pathlib import Path
import numpy as np
import torch
from verify_v17 import read, MAIN, ROOT, SCENES, write_csv, check

sys.path.insert(0, str(ROOT / "src/stddn"))
from utils.metrics import ot_with_time_mask, mmd_with_time_mask


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(1)
    result = []
    curves = []
    peaks = []
    for s in SCENES:
        f = args.traces / "main" / (s + "_0.npz")
        j = read(f.with_suffix(".json"))
        meta = j["meta"]
        with np.load(f) as z:
            a = dict(z)
        m = torch.from_numpy(a["valid"])
        label = torch.from_numpy(a["label"])
        processed = {}
        n = (m.sum(-1) > 1).sum().item()
        for k in MAIN:
            x = a[k + "_filled"]
            t = torch.from_numpy(x)
            v = j["metrics"][k]
            check(torch.linalg.vector_norm(t[m] - label[m], dim=-1).mean(), v["mae"])
            # Do not count duplicate trajectories as new experimental draws.
            key = hashlib.sha256(x[m.numpy()].tobytes()).digest()
            if key not in processed:
                ot = ot_with_time_mask(
                    t, label, m, eps=0.1, max_iter=100, reduction="mean", dvs="cpu"
                )
                mmd = mmd_with_time_mask(t, label, m, reduction="mean")
                assert np.isfinite([ot, mmd]).all()
                processed[key] = (k, ot, mmd)
            original, ot, mmd = processed[key]
            result.append(
                dict(
                    scene=s,
                    method=k,
                    frames=n,
                    ot_m2=ot,
                    mmd=mmd,
                    same_as=original,
                    torch=str(torch.__version__),
                )
            )
            print(s, k, original, n, round(ot, 6), round(mmd, 6), flush=True)
            dist = np.linalg.norm(x - a["full_filled"], axis=-1) * 1000
            raw = np.linalg.norm(a[k] - a["full"], axis=-1) * 1000
            use = m.numpy() & np.isfinite(raw)
            row, col = np.unravel_index(np.argmax(np.where(use, raw, -1)), raw.shape)
            check(raw[row, col], v["tail_mm"][-1], 0.002)
            peaks.append(
                dict(
                    scene=s,
                    method=k,
                    frame=int(row),
                    slot=int(col),
                    peak_mm=float(raw[row, col]),
                )
            )
            for frame in np.flatnonzero(m.numpy().any(-1)):
                v0 = m[frame].numpy()
                xx = dist[frame, v0]
                curves.append(
                    dict(
                        scene=s,
                        method=k,
                        frame=int(frame),
                        rel_s=(frame - meta["start"]) * meta["dt"],
                        n=len(xx),
                        mean_mm=float(xx.mean()),
                        max_mm=float(xx.max()),
                    )
                )
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "distributions.csv", result)
    write_csv(args.out / "peaks.csv", peaks)
    write_csv(args.out / "per_frame.csv", curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--traces", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    evaluate(p.parse_args())
