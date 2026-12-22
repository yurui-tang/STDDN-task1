"""Check clocks, split ownership, injected frames and kinematic feedback from raw obsmat."""
from pathlib import Path
import argparse
import json
import numpy as np


def check(root, data):
    for scene, cut in dict(ETH=950, Hotel=610, Zara1=470, Zara2=610).items():
        a = np.loadtxt(data / scene / "obsmat.txt")
        t = np.unique(a[:, 0], return_inverse=True)[1].ravel()
        ids = a[:, 1].astype(int)
        later = set(ids[t >= cut])
        earlier = set(ids[t < cut]) - later
        assert not earlier & later
        last = {i: a[np.flatnonzero(ids == i)[-1], [2, 4]] for i in later}
        fs = []
        truth = np.zeros((t.max() + 1 - cut, 27, 6), np.float32)
        valid = np.zeros(truth.shape[:2], bool)
        for j in range(len(truth)):
            group = np.flatnonzero(t == cut + j)
            indices = sorted(group, key=lambda i: ids[i])
            people = tuple(ids[indices])
            fs.append(people)
            for i, r in enumerate(indices):
                truth[j, i] = [*a[r, [2, 4, 5, 7]], *last[ids[r]]]
                if j > 0:
                    valid[j, i] = ids[r] in fs[j - 1]
        now = []
        prior = []
        events = 0
        for j, ped in enumerate(fs[:-1]):
            events += int(j == 0 or fs[j - 1] != ped)
            for i, x in enumerate(fs[j + 1]):
                if x in ped:
                    prior.append((j, ped.index(x)))
                    now.append((j + 1, i))
        now = tuple(np.array(now).T)
        prior = tuple(np.array(prior).T)
        clocks = {}
        for k in (1, 2, 4, 8):
            last_refresh = -k
            count = 0
            for i, ped in enumerate(fs[:-1]):
                if not i or ped != fs[i - 1] or i - last_refresh >= k:
                    count += 1
                    last_refresh = i
            clocks[k] = count
        for arch in ("tf", "sl"):
            key = arch + "_" + scene
            bank = json.loads((root / f"{key}_bank.json").read_text())
            assert bank["info"]["num_ids"] == len(earlier)
            for file in root.glob(f"bench_{key}_*.json"):
                record = json.loads(file.read_text())
                assert record["meta"]["events"] == events
                assert all(v["calls"] == clocks[v["k"]] for v in record["times"])
            with np.load(root / f"traces_{key}.npz") as store:
                np.testing.assert_array_equal(valid, store["valid"])
                np.testing.assert_array_equal(truth, store["truth"])
                for name, z in store.items():
                    if name in ("valid", "truth"):
                        continue
                    np.testing.assert_array_equal(z[~valid], truth[~valid])
                    np.testing.assert_array_equal(z[valid, 4:], truth[valid, 4:])
                    np.testing.assert_allclose(
                        z[now][:, :2],
                        z[prior][:, :2] + 0.4 * z[now][:, 2:4],
                        rtol=1.0e-6,
                        atol=2.0e-6,
                    )
        print(scene, len(earlier), len(later), valid.sum(), events, clocks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("datasets", type=Path)
    a = p.parse_args()
    check(a.run, a.datasets)
