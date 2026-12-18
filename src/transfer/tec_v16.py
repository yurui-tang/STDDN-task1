"""Port active-edge execution to the frozen TEC-RL attention policy on CPU."""

import sys, argparse, json
from pathlib import Path
import numpy as np
import torch
from tecrl_pilot import get_args, PPO, scene, rollout, sha
from utils.utils import unpack_state


def compact(model, state):
    own, goal, ext = unpack_state(state)
    personal = model.feature2(torch.cat((own, goal), dim=-1))
    # Use the upstream validity rule, including partially missing input rows.
    valid = ~ext.isnan().any(dim=-1)
    take = valid.flatten().nonzero().flatten()
    h = model.feature(ext.reshape(-1, 8).index_select(0, take))
    logits = model.attention.seq(h).flatten()
    scores = h.new_full((valid.numel(),), -torch.inf).index_copy_(0, take, logits)
    w = scores.view_as(valid).softmax(-1).masked_fill(~valid, 0.0)
    # Preserve upstream summation order and its all-missing-row convention.
    feat = h.new_zeros(valid.numel(), h.size(-1)).index_copy_(0, take, h)
    social = torch.einsum("Nof,No->Nf", feat.view(*valid.shape, -1), w)
    return torch.cat((personal, social), -1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    seed = args.seed
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = PPO(get_args()).eval()
    wt = Path("checkpoint/demonstration/model_final.bin")
    model.load_state_dict(torch.load(wt, map_location="cpu", weights_only=True))
    dense = model.generate_s

    def active(s):
        return compact(model, s)

    methods = {"dense": dense, "active": active}
    checks = []

    def audit(s):
        expected = dense(s)
        got = active(s)
        torch.testing.assert_close(expected, got, equal_nan=True, rtol=2e-5, atol=2e-5)
        keep = ~unpack_state(s)[2].isnan().any(-1)
        checks.append(
            [
                int(keep.sum()),
                keep.numel(),
                float((expected - got).abs().nan_to_num().max()),
            ]
        )
        return expected

    summary = dict(
        torch=torch.__version__,
        device="cpu",
        threads=torch.get_num_threads(),
        dtype=str(next(model.parameters()).dtype),
        cpu=next(
            x.split(":")[1].strip()
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if "model name" in x
        ),
        seed=seed,
        weights=sha(wt),
        steps=100,
        upstream="454cc90fedf2130e84fe8f1caf204c618067a70b",
        files={
            f: sha(Path(f))
            for f in (
                "model/ppo.py",
                "model/general.py",
                "environment/pedsim.py",
                "utils/utils.py",
                "tecrl_pilot.py",
            )
        },
        runs=[],
    )
    arrays = {}
    for dataset, pat in [("GC", "*1560-1620*"), ("UCY", "*162-216*")]:
        (path,) = (Path("dataset") / dataset).glob(pat)
        for frame in (250, 400):
            init = scene(path, frame, 100)
            prefix = f"{dataset}_{frame}_"
            checks.clear()
            # Activation audit outside the timer at each reference state.
            model.generate_s = audit
            audit_pos, _, _, _, _ = rollout(model, init, seed, "live", 1, 100)
            assert len(checks) == 100
            order = list(methods)[:: 1 if (seed + frame // 50) % 2 else -1]
            for name in order:
                model.generate_s = methods[name]
                rollout(model, init, seed, "live", 1, 12)
            pair = {}
            for name in order:
                model.generate_s = methods[name]
                pair[name] = rollout(model, init, seed, "live", 1, 100)
            ref, mask, rs, _, _ = pair["dense"]
            assert torch.equal(audit_pos, ref)
            truth = init[-1]
            labels = truth.isfinite().all(-1)
            arrays[prefix + "truth"] = truth.numpy()
            arrays[prefix + "audit"] = np.asarray(checks)
            item = dict(
                dataset=dataset,
                frame=frame,
                file=path.name,
                input_hash=sha(path),
                n=len(ref),
                order=order,
                valid_edges=sum(x[0] for x in checks),
                possible_edges=sum(x[1] for x in checks),
                max_feature_error=max(x[2] for x in checks),
                samples={},
            )
            for name, (pos, valid, rng, wall, calls) in pair.items():
                assert calls == 100 and torch.equal(rs, rng)
                delta = (pos - ref).norm(dim=-1)
                arrays[prefix + name] = pos.numpy()
                arrays[prefix + name + "_mask"] = valid.numpy()
                item["samples"][name] = dict(
                    seconds=wall,
                    points=pos.shape[0] * 100,
                    mean_m=float(delta.mean()),
                    max_m=float(delta.max()),
                    mae_m=float((pos - truth).norm(dim=-1)[labels].mean()),
                    mask_diff=int((valid != mask).sum()),
                )
            summary["runs"].append(item)
            print(item, flush=True)
    summary["paired"] = True
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
