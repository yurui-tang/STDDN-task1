"""Remove the stored external context only on reuse frames of the TEC-RL pilot."""

import json
import sys
from pathlib import Path

import torch

import tecrl_pilot as pilot


@torch.no_grad()
def run(out, seed):
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    model = pilot.PPO(pilot.get_args()).eval()
    weights = Path("checkpoint/demonstration/model_final.bin")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    folder = (
        Path(__file__).resolve().parents[2] / "docs/measured_results/transfer_dec15"
    )
    protocol = json.loads((folder / f"tec_extra_{seed}.json").read_bytes())
    assert pilot.sha(weights) == protocol["weights"]
    assert pilot.sha(Path(pilot.__file__)) == protocol["source"]
    responses = []
    current = pilot.current

    def erase(model, env, cached):
        return current(model, env, cached).index_fill_(
            1, torch.arange(32, cached.shape[-1]), 0.0
        )

    for row in protocol["runs"]:
        data = Path("dataset") / row["dataset"] / row["file"]
        assert pilot.sha(data) == row["input_sha"]
        init = pilot.scene(data, row["frame"], 100)
        ref = pilot.rollout(model, init, seed, "live", 1, 100)
        for period in [4, 12]:
            split = pilot.rollout(model, init, seed, "split", period, 100)
            try:
                pilot.current = erase
                zero = pilot.rollout(model, init, seed, "split", period, 100)
            finally:
                pilot.current = current
            assert torch.equal(ref[2], split[2]) and torch.equal(ref[2], zero[2])
            assert split[4] == zero[4] == row["samples"][f"split_{period}"]["refresh"]
            common = ref[1] & split[1] & zero[1]
            valid = torch.isfinite(init[-1]).all(-1)

            def score(item):
                drift = (item[0] - ref[0]).norm(dim=-1)
                return dict(
                    shift=drift.mean().item(),
                    common_shift=drift[common].mean().item(),
                    mae=(item[0] - init[-1]).norm(dim=-1)[valid].mean().item(),
                )

            kept = score(split)
            assert kept["shift"] == row["samples"][f"split_{period}"]["shift"]
            responses.append(
                dict(
                    file=row["file"],
                    frame=row["frame"],
                    period=period,
                    common=int(common.sum()),
                    kept=kept,
                    removed=score(zero),
                )
            )
    with out.open("x") as f:
        json.dump(
            dict(
                seed=seed,
                pilot=protocol["source"],
                source=pilot.sha(Path(__file__)),
                rng_checked=True,
                weights=protocol["weights"],
                rows=responses,
            ),
            f,
            allow_nan=False,
            indent=2,
        )
    print("matched", seed, len(responses))


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
