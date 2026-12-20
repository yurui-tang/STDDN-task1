from pathlib import Path
import sys
import numpy as np
from audit_v20 import read, sha, dump, dist


def strata(root, out):
    late = root / "late"
    rows = []
    seen = set()
    scripts = set()
    for key in read(late / "external/late.json"):
        path = late / "strata" / (key + ".json")
        note = read(path)
        trace = late / "entry1901" / (key + "_0.npz")
        meta = read(trace.with_suffix(".json"))["meta"]
        assert (
            sha(trace) == note["trace"]
            and meta["student"] == note["weights"]
            and note["clip"] == key
        )
        scripts.add(note["script"])
        with np.load(trace) as data, np.load(path.with_suffix(".npz")) as z:
            t, i, r, h = (z[k] for k in ["t", "i", "r", "h"])
            s = meta["start"]
            assert (
                s == note["start"]
                and len(i) == note["n"]
                and (r == t - t % 8).all()
                and (r >= s + 7).all()
            )
            alive = np.isfinite(data["live"][..., 0])
            u, j = np.nonzero(alive)
            valid = (u - u % 8 >= s + 7) & (u % 8 != 0)
            assert np.array_equal(u[valid], t) and np.array_equal(j[valid], i)
            assert np.array_equal(h, alive[t[:, None] + np.arange(-7, 1), i[:, None]])
            anchor = alive[r, i]
            short = ~h.all(1)
            assert not (~anchor & ~short).any()
            for k in ["base", "lift", "pool", "birth"]:
                err = dist(z[k], z["truth"])
                q2 = z[k + "_q2"]
                assert np.isfinite(err).all() and np.isfinite(q2).all()
                for name, mask in [
                    ("absent", ~anchor),
                    ("partial", anchor & short),
                    ("full", ~short),
                ]:
                    if not mask.any():
                        continue
                    rows.append(
                        dict(
                            scene=key,
                            method=k,
                            group=name,
                            points=mask.sum(),
                            labeled=int(data["valid"][t[mask], i[mask]].sum()),
                            mse_q=q2[mask].mean(),
                            mse_action=(err[mask] ** 2).mean(),
                            mean_action=err[mask].mean(),
                            max_action=err[mask].max(),
                        )
                    )
        seen.add(key)
    assert len(seen) == 10 and len(scripts) == 1
    out.mkdir(exist_ok=True, parents=True)
    dump(out, "strata", rows)
    for name in ["absent", "partial", "full"]:
        for k in ["base", "lift", "pool", "birth"]:
            s = [r for r in rows if r["group"] == name and r["method"] == k]
            n = sum(x["points"] for x in s)
            print(
                "STRATUM",
                name,
                k,
                len(s),
                n,
                sum(x["labeled"] for x in s),
                "RMS",
                float(
                    np.sqrt(
                        np.average(
                            [x["mse_action"] for x in s],
                            weights=[x["points"] for x in s],
                        )
                    )
                ),
            )


if __name__ == "__main__":
    strata(*map(Path, sys.argv[1:]))
