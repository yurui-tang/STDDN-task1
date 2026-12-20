"""Four additional locked recordings. Use a common 80ms grid within observed contiguous segments."""
import sys, hashlib, urllib.request, json
from pathlib import Path
import numpy as np
from external_v18 import REV


def convert(src, key, hz):
    data = np.loadtxt(src)
    assert data.shape[1] == 5 and np.isfinite(data).all()
    data[:, 1] -= data[:, 1].min()
    grid = np.arange(500) * hz * 0.08
    tracks = []
    for who in np.unique(data[:, 0]):
        a = data[data[:, 0] == who]
        a = a[np.argsort(a[:, 1])]
        assert (np.diff(a[:, 1]) > 0).all()
        for part in np.split(a, np.flatnonzero(np.diff(a[:, 1]) > 1) + 1):
            ix = np.flatnonzero((grid >= part[0, 1]) & (grid <= part[-1, 1]))
            if len(ix) < 32:
                continue
            x, y = (np.interp(grid[ix], part[:, 1], part[:, j]) for j in [2, 3])
            tracks.append(list(zip(x.tolist(), y.tolist(), ix.tolist())))
    assert len(tracks) > 6
    arr = np.empty(4, dtype=object)
    arr[:] = [
        dict(version="v2.2", time_unit=0.08, source="PedPy-" + key, begin_time=0),
        tracks,
        [[p[-1]] for p in tracks],
        [],
    ]
    return arr


if __name__ == "__main__":
    base = Path(sys.argv[1])
    base.mkdir(exist_ok=True, parents=True)
    source = Path(__file__).resolve().parents[1] / "docs/v19_external.json"
    notes = {}
    for key, (path, hz, sha) in json.loads(source.read_text()).items():
        src = base / (key + ".txt")
        if not src.exists():
            buf = urllib.request.urlopen(
                f"https://raw.githubusercontent.com/PedestrianDynamics/PedPy/{REV}/"
                + path,
                timeout=120,
            ).read()
            assert hashlib.sha256(buf).hexdigest() == sha
            src.write_bytes(buf)
        assert hashlib.sha256(src.read_bytes()).hexdigest() == sha
        a = convert(src, key, hz)
        dest = base / (key + ".npy")
        np.save(dest, a)
        notes[key] = dict(
            sha=sha,
            file=path,
            revision=REV,
            tracks=len(a[1]),
            samples=sum(map(len, a[1])),
            npy=hashlib.sha256(dest.read_bytes()).hexdigest(),
            hz=hz,
        )
        print(key, len(a[1]), notes[key]["samples"])
    (base / "sources19.json").write_text(json.dumps(notes, indent=2))
