"""Exploratory X23-R. The count-matched reference is not an online policy."""
import sys, random
import torch
import numpy as np
from x23_core import (
    ARCH,
    SPLIT,
    Teacher,
    SEEDS,
    OUT,
    save,
    sha,
    init,
    sync,
    frames,
    advance,
)
from x23_bench import Engine


def spread(events, schedule):
    spans = [t for t, flag in enumerate(events) if flag] + [len(events)]
    result = []
    for i, j in zip(spans, spans[1:]):
        count = sum(schedule[i:j])
        assert count and (j - i) <= count * 4
        starts = {k * (j - i) // count for k in range(count)}
        result.extend(int(k in starts) for k in range(j - i))
        assert sum(result[i:j]) == count
    return result


class Guard(Engine):
    def step(self, n, op):
        if op != "trial":
            return super().step(n, op)
        x = self.state[:n]
        z = self.anchor[:n] + (self.student(self.net.features(x)) - self.last[:n])
        u = self.net.decode(z, x)
        self.risk[:n].add_(0.4 * torch.linalg.vector_norm(u - self.velocity[:n], dim=1))
        self.peak.copy_(self.risk[:n].max())
        # Both the rule and its status are independent of the next roster/observation.
        self.candidate.copy_(advance(x, u, self.indices, self.obs))

    def capture(self):
        self.risk = self.state.new_zeros(27)
        self.velocity = self.state.new_zeros(27, 2)
        self.peak = self.state.new_zeros(())
        self.candidate = torch.zeros_like(self.state)
        for op in ["live", "fresh", "delta", "trial"]:
            t = sync()
            for n in self.sizes:
                self.state.zero_()
                self.indices.fill_(n)
                self.obs.zero_()
                for _ in range(3):
                    self.step(n, op)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self.step(n, op)
                self.cache[n, op] = g
            self.walls[op] = sync() - t

    def adaptive(self, budget, scheduled=None):
        self.state.copy_(self.truth[0])
        self.trace[0].copy_(self.state)
        ticks = 0
        clock = []
        extra = 0
        trials = 0
        for t, (n, changed, ix, obs, record) in enumerate(self.transitions):
            self.indices.copy_(ix)
            self.obs.copy_(obs)
            if scheduled is not None:
                fire = bool(scheduled[t])
                assert fire or (not changed and ticks < 4)
            else:
                fire = changed or ticks >= 4
            if not fire and budget:
                self.cache[n, "trial"].replay()
                trials += 1
                fire = self.peak.item() > budget
                extra += int(fire)
            if fire:
                self.cache[n, "fresh"].replay()
                ticks = 0
                if budget:
                    # If IDs have changed on writeback this vector will never be read:
                    # next input is forced fresh on all roster changes.
                    self.velocity.copy_(self.state[:, 2:4])
                    self.risk.zero_()
            elif budget:
                self.state.copy_(self.candidate)
            else:
                self.cache[n, "delta"].replay()
            clock.append(int(fire))
            ticks += 1
            record.copy_(self.state)
        return dict(calls=sum(clock), clock=clock, rejected=extra, trials=trials)


@torch.inference_mode()
def measure(arch, scene, rep):
    key = arch + "_" + scene
    path = OUT / f"guard_{key}_{rep}.json"
    if path.exists():
        return
    fs, _ = frames(scene, False)
    net = Teacher(arch, scene)
    e = Guard(net, fs)
    e.capture()
    e.run("live", 1)
    ref = e.trace.clone()
    events = [changed for _, changed, *rest in e.transitions]
    rng = random.Random(764 + rep)
    timings = []
    scores = []
    arrays = {}
    seed = SEEDS[0]
    e.load(key, "phase", seed)

    def play(tag):
        if tag == "live":
            return dict(calls=e.run("live", 1), rejected=0, trials=0)
        if tag == "base":
            return dict(calls=e.run("phase", 4), rejected=0, trials=0)
        return e.adaptive(int(tag) / 100)

    for warm in [True, False]:
        tags = ["live", "base", "5", "15"]
        rng.shuffle(tags)
        for tag in tags:
            start = sync()
            stats = play(tag)
            ms = (sync() - start) * 1000
            timings.append(dict(tag=tag, warm=warm, ms=ms, **stats))
            if not warm:
                timings[-1].update(e.score(ref))
    if rep == 0:
        for seed in SEEDS:
            e.load(key, "phase", seed)
            e.run("phase", 4)
            base = e.trace.clone()
            for tag in ["base", "5", "15"]:
                stats = play(tag)
                s = e.score(ref)
                scores.append(dict(tag=tag, seed=seed, **stats, **s))
                arrays[f"{tag}_{seed}"] = e.trace.cpu().numpy()
                if tag == "base":
                    assert torch.equal(base, e.trace)
                    continue
                # Rerun with forced trigger bits and no decision code. Identical actions must follow.
                guarded = e.trace.clone()
                e.adaptive(0, stats["clock"])
                assert torch.equal(e.trace, guarded)
                sched = spread(events, stats["clock"])
                ctrl = e.adaptive(0, sched)
                assert ctrl["calls"] == stats["calls"]
                scores.append(dict(tag="even" + tag, seed=seed, **ctrl, **e.score(ref)))
                arrays[f"even{tag}_{seed}"] = e.trace.cpu().numpy()
        np.savez_compressed(OUT / f"risk_{key}.npz", **arrays)
    save(
        path,
        dict(
            arch=arch,
            scene=scene,
            rep=rep,
            src=sha(__file__),
            setup=e.walls,
            events=events,
            timing=timings,
            quality=scores,
        ),
    )
    print(
        key,
        rep,
        [
            (r["tag"], round(r["ms"], 2), r["calls"], round(r["mm"], 1))
            for r in timings
            if not r["warm"]
        ],
        flush=True,
    )


if __name__ == "__main__":
    init()
    for arch in ARCH:
        for scene in SPLIT:
            measure(arch, scene, int(sys.argv[1]))
