"""Sealed non-overlapping intervals defined in docs/V22_PROTOCOL.md."""

from pathlib import Path
import json, sys, io, hashlib, numpy as np
from external_v19 import convert
from external_v18 import REV


def split(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    tests = {}
    rejected = {}
    for ver in [18, 19, 20]:
        specs = json.loads(
            (
                Path(__file__).resolve().parents[1] / "docs" / f"v{ver}_external.json"
            ).read_text()
        )
        for k, (path, *data) in specs.items():
            orig = src / (k + ".txt" if ver == 19 else Path(path).name)
            assert hashlib.sha256(orig.read_bytes()).hexdigest() == data[-1]
            hz = 25 if ver == 18 else 16 if ver == 20 else data[0]
            a = np.loadtxt(orig)
            t = int(a[:, 1].min()) + (40 if ver == 20 else 80) * hz
            # Previous 500 point 16 Hz grid ends at 638.72, interpolation <=639.
            assert int(np.ceil(499 * hz * 0.08)) < 40 * hz
            if int(a[:, 1].max()) - t + 1 < 20 * hz:
                rejected[k] = dict(
                    reason="less_than_20s",
                    remaining_frames=int(a[:, 1].max()) - t + 1,
                    hz=hz,
                )
                continue
            a = a[(a[:, 1] >= t) & (a[:, 1] < t + 40 * hz)].copy()
            assert a[:, 1].min() == t
            if ver == 20 or k.startswith("bi"):
                a[:, 2:4] *= 0.01
            buf = io.StringIO()
            np.savetxt(buf, a)
            buf.seek(0)
            name = "test" + k
            v = convert(buf, name, hz)
            f = dest / (name + ".npy")
            np.save(f, v)
            tests[name] = dict(
                group="ABC"[ver - 18],
                revision=REV,
                file=path,
                sha=data[-1],
                first=t,
                last=int(a[:, 1].max()),
                hz=hz,
                tracks=len(v[1]),
                samples=sum(map(len, v[1])),
                npy=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
            print(name, len(v[1]), tests[name]["samples"])
    for k, d in [("test", tests), ("excluded", rejected)]:
        (dest / (k + ".json")).write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    split(*map(Path, sys.argv[1:]))
