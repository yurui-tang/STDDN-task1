"""Lifted training and reduced inference. Eliminate both decoder-null and temporal constant terms."""
import sys, json, torch
from pathlib import Path
from benchmark_clock_v6 import load, sha
from transport_v8 import restore
from quotient_v19 import project, block


@torch.no_grad()
def export(net, root, d, seed):
    before = root / "weights" / f"{d}_wide_{seed}.pt"
    after = root / "weights" / f"{d}_lift_{seed}.pt"
    assert not after.exists()
    m = restore(before)
    off, wh = block(net)
    m[-1] = project(wh, m[-1])
    m[-1].bias.zero_()
    # This checkpoint is valid ONLY on the anchored path, never as a stand-alone predictor.
    src = json.loads(before.with_suffix(".json").read_text())
    assert sha(before) == src["weight"]
    torch.save(m.state_dict(), after)
    note = dict(
        dataset=d,
        method="lift",
        seed=seed,
        weight=sha(after),
        initial=src["weight"],
        script=sha("lift_v20.py"),
        compiler=sha("quotient_v19.py"),
        steps=0,
        width=m[-1].out_features,
        params=sum(p.numel() for p in m.parameters()),
        train=src["train"],
        seconds=0,
    )
    after.with_suffix(".json").write_text(json.dumps(note, indent=2))
    print("FOLDED", d, seed, src["width"], note["width"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    d, root, seed = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    tr, _, _ = load(d)
    export(tr.model.pre_model, root, d, seed)
