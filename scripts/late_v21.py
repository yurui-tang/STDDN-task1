"""Time-disjoint follow-up segments. Do not read positions across the split."""

from pathlib import Path
import json, sys, io, hashlib, numpy as np
from external_v19 import convert
from external_v18 import REV


def main(early, later):
    docs = Path(__file__).resolve().parents[1] / "docs"
    later.mkdir(exist_ok=True, parents=True)
    notes = {}
    for ver in [18, 19]:
        for key, (path, *spec) in json.loads(
            (docs / f"v{ver}_external.json").read_text()
        ).items():
            hz = 25 if ver == 18 else spec[0]
            src = early / (Path(path).name if ver == 18 else key + ".txt")
            assert hashlib.sha256(src.read_bytes()).hexdigest() == spec[-1]
            a = np.loadtxt(src)
            t0 = int(a[:, 1].min()) + 40 * hz
            a = a[(a[:, 1] >= t0) & (a[:, 1] < t0 + 40 * hz)].copy()
            assert int(a[:, 1].min()) == t0
            if key.startswith("bi"):
                a[:, 2:4] *= 0.01
            buf = io.StringIO()
            np.savetxt(buf, a)
            buf.seek(0)
            name = "late" + key
            v = convert(buf, name, hz)
            dest = later / (name + ".npy")
            np.save(dest, v)
            notes[name] = dict(
                revision=REV,
                file=path,
                sha=spec[-1],
                first=t0,
                last=int(a[:, 1].max()),
                hz=hz,
                tracks=len(v[1]),
                samples=sum(map(len, v[1])),
                npy=hashlib.sha256(dest.read_bytes()).hexdigest(),
            )
            print(name, notes[name]["tracks"], notes[name]["samples"])
    (later / "late.json").write_text(json.dumps(notes, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
