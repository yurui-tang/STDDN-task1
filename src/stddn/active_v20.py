"""Additional counterfactual for empty opportunities; uses recorded support offline only."""
import json, sys
from pathlib import Path
import torch, numpy as np
from benchmark_clock_v6 import load, setup, run, sha
from benchmark_state_v7 import score, digest, verify_injected
from benchmark_depth_v5 import RISK
from schedule_v20 import variants


@torch.inference_mode()
def main(root, d):
    src = root / "risk" / f"{d}_0.json"
    prev = json.loads(src.read_text())
    path = root / "active"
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
    ticks = prev["paths"]["old-dense"]["history"]
    step = RISK["datasets"][d]["max_cache_age"] // 4
    live_frame = np.isfinite(data["old-dense"][..., 0]).any(-1)
    opportunity = [start] + [
        t for t in range(start + 1, len(live)) if t % step == 0 and live_frame[t]
    ]
    ix = [opportunity.index(t) for t in ticks]
    for name, ranks in variants(ix):
        wanted = [opportunity[j] for j in ranks]
        assert len(wanted) == len(ticks)
        cfg = setup(tr, d, "fixed", "window")
        cfg.clock_mode = "forced"
        cfg.forced_ticks = wanted
        result, st, _, arr = run(tr, scene, start)
        verify_injected(scene, arr, injection)
        assert digest(scene) == prev["meta"]["digest"]
        actual = st["history_frames"]
        refs[name] = (result.position.clone(), result.mask_p.float().clone())
        save[name] = result.position.cpu().numpy()
        out[name] = dict(wanted=wanted, actual=actual, matched=actual == wanted)
    assert np.array_equal(save["exact"], data["old-dense"], equal_nan=True)
    metrics = score(scene, start, refs)
    for k, v in out.items():
        m = metrics[k]
        v.update(mm=1000 * m["drift"], mae=m["mae"], fde=m["fde"])
    np.savez_compressed(path / (d + ".npz"), **save)
    record = dict(
        scene=d,
        opportunities=opportunity,
        source=sha(src),
        script=sha("active_v20.py"),
        tests=out,
    )
    (path / (d + ".json")).write_text(json.dumps(record, allow_nan=False))
    print(
        "ACTIVE",
        d,
        [(k, len(v["actual"]), round(v["mm"], 4)) for k, v in out.items()],
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(Path(sys.argv[1]), sys.argv[2])
