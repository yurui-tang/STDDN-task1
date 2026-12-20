"""Download by immutable revision or use local raw files. No fitted transforms."""

from pathlib import Path
import hashlib, json, sys, urllib.request
import numpy as np

REV = "088318d0eb821d5085b58948819cc8ddea5b6ea3"


def convert(src, key):
    a = np.loadtxt(src)
    assert a.shape[1] == 5 and np.isfinite(a).all()
    assert np.equal(a[:, :2], a[:, :2].round()).all()
    a[:, 1] -= a[:, 1].min()
    if key.startswith("bi"):
        a[:, 2:4] *= 0.01
    a = a[a[:, 1] < 1000]
    tracks = []
    for identity in np.unique(a[:, 0]):
        r = a[a[:, 0] == identity]
        r = r[np.argsort(r[:, 1])]
        assert (np.diff(r[:, 1]) > 0).all()
        for run in np.split(r, np.where(np.diff(r[:, 1]) != 1)[0] + 1):
            even = run[run[:, 1] % 2 == 0]
            if len(even) >= 32:
                tracks.append(
                    [(float(x), float(y), int(t // 2)) for _, t, x, y, _ in even]
                )
    assert len(tracks) >= 6
    raw = np.empty(4, dtype=object)
    raw[:] = [
        dict(version="v2.2", time_unit=0.08, source="PedPy-" + key, begin_time=0),
        tracks,
        [[z[-1]] for z in tracks],
        [],
    ]
    return raw


def main(base):
    source = Path(__file__).resolve().parents[1] / "docs/v18_external.json"
    base.mkdir(exist_ok=True, parents=True)
    notes = {}
    for key, (rel, sha) in json.loads(source.read_text()).items():
        path = base / Path(rel).name
        url = f"https://raw.githubusercontent.com/PedestrianDynamics/PedPy/{REV}/" + rel
        if not path.exists():
            with urllib.request.urlopen(url, timeout=90) as fp:
                data = fp.read()
                assert hashlib.sha256(data).hexdigest() == sha
                path.write_bytes(data)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        raw = convert(path, key)
        dest = base / (key + ".npy")
        np.save(dest, raw)
        notes[key] = dict(
            file=rel,
            sha=sha,
            revision=REV,
            tracks=len(raw[1]),
            samples=sum(map(len, raw[1])),
            npy=hashlib.sha256(dest.read_bytes()).hexdigest(),
        )
        print(key, len(raw[1]), notes[key]["samples"])
    (base / "sources.json").write_text(json.dumps(notes, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
