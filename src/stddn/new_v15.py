"""Frozen ETH pair on three supplementary recordings, no overlap of temporal windows within files."""

from pathlib import Path
from argparse import Namespace
import sys
import torch
from benchmark_clock_v6 import load, sha
from benchmark_depth_v5 import fresh_batch
from benchmark_refresh import first_active_start
from data.data import RawData, TimeIndexedPedData
from study_v15 import run
from zara_v12 import HASH, convert

SOURCES = {
    3: (
        "crowds_zara03",
        5,
        "16b3e899932c4baacd07f45013d5b921f90bc5a29eb2b0fe42f4d7c904ac3108",
    ),
    4: (
        "students003",
        3,
        "e25798b660634330aa89f8bb259425de720e84d0873902726c1d1f4ccff21d6c",
    ),
    5: (
        "uni_examples",
        4,
        "61f432c0ab3070ed0ef150fbeabcd7baf839cab5495a46e6105bd747f0a092a7",
    ),
}
URL = "https://raw.githubusercontent.com/abduallahmohamed/Social-STGCNN/333d3a57b4d2705e129b21aefefa09c79b2b9ae1/datasets/raw/all_data/"


def main(src, out):
    torch.set_num_threads(1)
    tr, _, _ = load("eth")
    cfg = tr.model.config
    for i, (name, count, digest) in SOURCES.items():
        HASH[i] = digest
        for sec in range(0, count * 60, 60):
            clip = i * 10000 + sec
            path = out / f"{name}_{sec}.npy"
            convert(src / (name + ".txt"), i, sec, path)
            raw = RawData()
            raw.load_trajectory_data(str(path), cfg.grid_size)
            scene = TimeIndexedPedData()
            scene.make_dataset(cfg, raw)
            scene.set_dataset_info(scene, raw, list(range(len(scene))))
            start = first_active_start(fresh_batch(tr, scene), cfg.skip_frames)
            args = Namespace(
                output=str(out),
                dataset="eth",
                injection="window",
                rounds=0,
                rep=0,
                methods="live retain_12 free_12 guard_12 fused_12 guard_8 fused_8 guard_24 fused_24".split(),
                exact=False,
                trace=True,
                url=URL + name + ".txt",
                clip_s=sec,
                sha256=digest,
                script=sha("new_v15.py"),
            )
            run(args, tr, scene, start, clip)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
