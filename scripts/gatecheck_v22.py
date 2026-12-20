"""Check finite ReLU errors, frozen-state support, and a sharp context-free bound."""

from pathlib import Path
import sys, numpy as np
from audit_v20 import read, sha, dump


def geometry(z, d, B, K):
    # Actual action perturbation for the supplied FP32 preactivations, in FP64 arithmetic.
    g = z > 0
    actual = (np.maximum(0, z + d) - np.maximum(0, z)) @ B.T
    tangent = (g * d) @ B.T
    hinge = np.maximum(0, np.abs(d) - np.abs(z)) * (
        ((z > 0) & (d < 0)) | ((z <= 0) & (d > 0))
    )
    assert np.max(np.abs(actual - tangent - hinge @ B.T)) < 1.0e-10
    cube = 0.5 * (np.abs(d) @ np.abs(B).T + np.abs(d @ B.T)).max(1)
    bound = (hinge @ np.abs(B).T).max(1)
    assert np.all(np.abs(actual).max(1) <= cube + 1e-10)
    assert np.all(np.abs(actual - tangent).max(1) <= bound + 1e-10)
    return np.column_stack(
        [
            (actual**2).sum(1),
            (tangent**2).sum(1),
            ((actual - tangent) ** 2).sum(1),
            ((d @ K) * d).sum(1),
            cube**2,
            bound**2,
            (hinge > 0).any(1),
        ]
    )


def check(root, out):
    files = read(root / "external/test.json")
    rows = []
    mat = {}
    counts = {}
    precision = []
    for p in ["entry", "window"]:
        for name in files:
            f = root / ("gates_" + p) / (name + ".json")
            note = read(f)
            tr = root / ("test_" + p + "1901") / (name + "_0.npz")
            assert note["trace"] == sha(tr) and note["clip"] == name
            with np.load(f.with_suffix(".npz")) as a, np.load(tr) as trace:
                t, i, r = a["t"], a["i"], a["r"]
                h, hr = a["h"], a["hr"]
                pos = trace["live"]
                for it, mask in [(t, h), (r, hr)]:
                    assert np.array_equal(
                        np.isfinite(
                            pos[it[:, None] + np.arange(-7, 1), i[:, None]]
                        ).all(-1),
                        mask,
                    )
                assert (
                    np.all((r % 8 == 0) & (r < t) & (t - r < 8)) and len(i) == note["n"]
                )
                m = np.select([~hr[:, -1], ~h.all(1), ~hr.all(1)], [0, 1, 2], default=3)
                keep = (t + 1 < len(pos)) & ~trace["injection"][
                    np.minimum(t + 1, len(pos) - 1), i
                ]
                subsets = {
                    "all": np.ones(len(m), bool),
                    "absent": m == 0,
                    "short": m == 1,
                    "cross": m == 2,
                    "mature": m == 3,
                    "kept": keep,
                }
                z = a["z"].astype(float)
                B = a["B"]
                K = a["K"]
                assert np.linalg.eigvalsh(K).min() > -1e-10
                for k in ["base", "pool", "birth", "phase"]:
                    assert (
                        note["weights"][k]
                        == read(tr.with_suffix(".json"))["meta"]["student"][k]
                    )
                    q = a[k + "_dq"].astype(float)
                    y = geometry(z, q, B, K)
                    diff = (np.maximum(z + q, 0) - np.maximum(z, 0)) @ B.T
                    err = np.max(
                        np.abs(diff - (a[k].astype(float) - a["truth"].astype(float)))
                    )
                    precision.append(err)
                    assert err < 5e-6
                    for label, take in subsets.items():
                        if not take.any():
                            continue
                        key = (p, k, label)
                        part = y[take].sum(0)
                        n = int(take.sum())
                        counts[key] = counts.get(key, 0) + n
                        mat[key] = mat.get(key, 0) + part
                        rows.append(
                            dict(
                                protocol=p,
                                method=k,
                                stratum=label,
                                file=name,
                                n=n,
                                rms=np.sqrt(part[0] / n),
                                switches=int(part[-1]),
                            )
                        )
    sums = []
    for (p, k, label), v in mat.items():
        n = counts[p, k, label]
        u = np.sqrt(v[:-1] / n)
        sums.append(
            dict(
                protocol=p,
                method=k,
                stratum=label,
                n=n,
                rms=u[0],
                linear=u[1],
                remainder=u[2],
                blind=u[3],
                envelope=u[4],
                hinge_bound=u[5],
                switches=int(v[-1]),
            )
        )
    print("Matched FP32 action check, maximum absolute discrepancy:", max(precision))
    dump(out, "gate_files", rows)
    dump(out, "gate_summary", sums)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
