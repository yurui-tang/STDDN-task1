"""Two frozen transfer probes per Zara recording. Same teacher and proxy for both."""

from pathlib import Path
from argparse import Namespace
import argparse
import hashlib
import numpy as np
from benchmark_topology import bench
from benchmark_clock_v6 import load
from benchmark_depth_v5 import fresh_batch
from benchmark_refresh import first_active_start
from data.data import RawData, TimeIndexedPedData

HASH = {
    1: "1147a1962a09abfb86f28c6cddcac862e095a0cf129b3016385b69eacdd09d85",
    2: "8a649d0f8c9ae75c87c4d23a85f892786b0aa30266e996c7be03e69dafff22ff",
}


def convert(src, n, sec, path):
    assert hashlib.sha256(src.read_bytes()).hexdigest() == HASH[n]
    a = np.loadtxt(src)
    assert a.shape[1] == 4 and np.all(a[:, 0] % 10 == 0)
    out = []
    targets = []
    for j in np.unique(a[:, 1]):
        rows = a[a[:, 1] == j]
        frames = (rows[:, 0] / 10).astype(int)
        # Split on gaps, preserving IDs only within a contiguous track. No gap filling.
        for t in np.split(
            np.arange(len(rows)), np.flatnonzero(np.diff(frames) != 1) + 1
        ):
            if len(t) < 2:
                continue
            at = frames[t] * 5
            begin = sec * 125 // 10
            qs = np.arange(max(at.min(), begin), min(at.max() + 1, begin + 750))
            if len(qs) < 32:
                continue
            points = [
                (float(x), float(y), int(q - begin))
                for x, y, q in zip(
                    np.interp(qs, at, rows[t, 2]), np.interp(qs, at, rows[t, 3]), qs
                )
            ]
            out.append(points)
            targets.append([points[-1]])
    assert len(out) > 6
    raw = np.empty(4, dtype=object)
    raw[:] = [
        dict(version="v2.2", time_unit=0.08, source="Zara", begin_time=sec),
        out,
        targets,
        [],
    ]
    np.save(path, raw)


def run(source, folder, rep):
    tr, _, _ = load("eth")
    cfg = tr.model.config
    for n in (1, 2):
        for sec in (20, 200):
            path = folder / f"zara{n}-{sec}.npy"
            convert(source / f"zara{n}.txt", n, sec, path)
            raw = RawData()
            raw.load_trajectory_data(str(path), cfg.grid_size)
            scene = TimeIndexedPedData()
            scene.make_dataset(cfg, raw)
            scene.set_dataset_info(scene, raw, list(range(len(scene))))
            start = first_active_start(fresh_batch(tr, scene), cfg.skip_frames)
            args = Namespace(
                output=str(folder),
                dataset="eth",
                injection="window",
                student=830,
                rounds=2,
                rep=rep,
                methods="live features_4 response_12 retain_12 retain_24 degree_12 linear_12".split(),
                zara=n,
                seconds=sec,
                source_hash=HASH[n],
                conversion=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            )
            bench(args, tr, scene, start, n * 10000 + sec)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("rep", type=int)
    a = p.parse_args()
    run(a.source, a.out, a.rep)
