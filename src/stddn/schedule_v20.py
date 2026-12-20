"""Offline timing placement control. Never presented as an online scheduling policy."""
from pathlib import Path
import json, sys
import torch, numpy as np
from benchmark_clock_v6 import load, setup, run, sha
from benchmark_state_v7 import score, digest, verify_injected


def variants(ticks):
    rng = np.random.default_rng(202612)
    yield "exact", ticks
    a = ticks[1:]
    g = np.diff(a)
    assert len(g) > 3

    def compose(d):
        return [ticks[0], a[0]] + (a[0] + np.cumsum(d)).tolist()

    yield "reversed", compose(g[::-1])
    yield "shifted", compose(np.roll(g, len(g) // 2))
    for s in range(6):
        yield "shuffle" + str(s), compose(rng.permutation(g))
    # First/second/last and total budget fixed, internal gaps balanced on the dense grid.
    step = int(np.gcd.reduce(g))
    assert all(g % step == 0)
    yield "even", [ticks[0]] + (
        a[0]
        + step * np.rint(np.linspace(0, (a[-1] - a[0]) // step, len(a))).astype(int)
    ).tolist()


@torch.inference_mode()
def main(root, d):
    src = root / "risk" / f"{d}_0.json"
    prev = json.loads(src.read_text())
    path = root / "schedule"
    path.mkdir(exist_ok=True)
    assert not (path / (d + ".json")).exists()
    tr, scene, start = load(d)
    assert digest(scene) == prev["meta"]["digest"]
    data = np.load(src.with_suffix(".npz"))
    injection = torch.from_numpy(data["injection"]).cuda()
    live = torch.from_numpy(data["live"]).cuda()
    refs = {"full": (live, live[..., 0].isfinite().float())}
    out = {}
    save = {}

    def one(name, rule, schedule=None):
        cfg = setup(tr, d, rule, "window")
        if schedule is not None:
            cfg.clock_mode = "forced"
            cfg.forced_ticks = schedule
        result, st, _, arr = run(tr, scene, start)
        verify_injected(scene, arr, injection)
        assert digest(scene) == prev["meta"]["digest"]
        ticks = st["history_frames"]
        refs[name] = (result.position.clone(), result.mask_p.float().clone())
        save[name] = result.position.cpu().numpy()
        out[name] = dict(
            wanted=schedule,
            actual=ticks,
            matched=ticks == schedule if schedule else None,
        )
        return ticks

    for name, rule in [("standard", "corrected"), ("dense", "dense")]:
        one(name, rule)
    for source, ticks in [
        ("legacy", prev["paths"]["old-dense"]["history"]),
        ("remember", out["dense"]["actual"]),
    ]:
        for k, frames in variants(ticks):
            name = source + "_" + k
            assert len(frames) == len(ticks) and sorted(set(frames)) == frames
            one(name, "fixed", frames)
            if k == "exact":
                assert out[name]["matched"]
                ref = data["old-dense"] if source == "legacy" else save["dense"]
                assert np.array_equal(ref, save[name], equal_nan=True)
    metrics = score(scene, start, refs)
    for k, v in out.items():
        m = metrics[k]
        v.update(mm=1000 * m["drift"], mae=m["mae"], fde=m["fde"])
    np.savez_compressed(path / (d + ".npz"), **save)
    record = dict(scene=d, source=sha(src), script=sha("schedule_v20.py"), tests=out)
    (path / (d + ".json")).write_text(json.dumps(record, allow_nan=False))
    print(
        "SCHEDULE",
        d,
        [(k, len(v["actual"]), round(v["mm"], 4)) for k, v in out.items()],
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(Path(sys.argv[1]), sys.argv[2])
