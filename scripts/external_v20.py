from pathlib import Path
import sys, json, hashlib, urllib.request, io
import numpy as np
from external_v18 import REV
from external_v19 import convert

if __name__ == "__main__":
    base = Path(sys.argv[1])
    base.mkdir(exist_ok=True, parents=True)
    source = Path(__file__).resolve().parents[1] / "docs/v20_external.json"
    notes = {}
    for key, (path, sha) in json.loads(source.read_text()).items():
        src = base / Path(path).name
        if not src.exists():
            buf = urllib.request.urlopen(
                f"https://raw.githubusercontent.com/PedestrianDynamics/PedPy/{REV}/"
                + path,
                timeout=120,
            ).read()
            assert hashlib.sha256(buf).hexdigest() == sha
            src.write_bytes(buf)
        assert hashlib.sha256(src.read_bytes()).hexdigest() == sha
        # PedPy docs/source/notebooks/fundamental_diagram.ipynb sets cm, 16 Hz for uo-*.txt.
        data = np.loadtxt(src)
        data[:, 2:4] *= 0.01
        buf = io.StringIO()
        np.savetxt(buf, data)
        buf.seek(0)
        a = convert(buf, key, 16)
        dest = base / (key + ".npy")
        np.save(dest, a)
        notes[key] = dict(
            sha=sha,
            file=path,
            revision=REV,
            tracks=len(a[1]),
            samples=sum(map(len, a[1])),
            npy=hashlib.sha256(dest.read_bytes()).hexdigest(),
            hz=16,
        )
        print(key, len(a[1]), notes[key]["samples"])
    (base / "sources20.json").write_text(json.dumps(notes, indent=2))
