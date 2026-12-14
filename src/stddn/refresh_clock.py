"""Clocks for batch-one STDDN. The scheduler consumes arrivals up to the current tick only."""


def schedule(mode, counts, start, end, period, history=8, observed=24, phase=0):
    if period < 1 or history < 1 or observed < history or not 0 <= start < end:
        raise ValueError("invalid clock settings")
    if mode == "fixed":
        return {start, *range(start + 1 + (phase - start - 1) % period, end, period)}
    if mode not in ("deadline", "capped", "budget", "balanced"):
        raise ValueError(mode)
    # At e+observed-1 the current query can still enter the first free decoder step.
    slots = {start}
    last = start
    next_tick = start + period - start % period
    for t in range(start + 1, end):
        e = t - observed + 1
        due = e > start and counts[e] > 0 and last < e + history - 1
        if mode in ("deadline", "capped"):
            fire = due or (mode == "capped" and t - last >= period)
        else:
            # Spend only the current slot. A pulled-forward tick cancels the original one.
            # balanced bounds the shift at both ends and avoids two adjacent refreshes.
            advance = period // 2 if mode == "balanced" else period - 1
            fire = t == next_tick or (
                next_tick < end
                and due
                and t >= next_tick - advance
                and t - last >= period - advance
            )
            if fire:
                next_tick += period
        if fire:
            slots.add(t)
            last = t
    return slots


def make_clock(cfg, entry, start, end):
    mode = cfg.clock_mode
    if mode == "forced":
        ticks = set(cfg.forced_ticks)
        if start not in ticks or min(ticks) < start or max(ticks) >= end:
            raise ValueError("invalid replay clock")
        return ticks
    # The recorded-stream implementation amortizes the host copy. schedule() is prefix causal.
    counts = None if mode == "fixed" else entry[0].sum(-1).tolist()
    return schedule(
        mode,
        counts,
        start,
        end,
        cfg.clock_period,
        cfg.num_history_feature,
        cfg.skip_frames - 1,
        getattr(cfg, "phase", 0),
    )


class InteractionClock:
    """At an uncovered observation deadline, spend the next scheduled query only
    if an entrant may approach another active walker before the next query.
    Time unit is seconds. The distance threshold is diagnostic, not a guarantee.
    """

    def __init__(self, cfg, entry, start, end):
        self.period = cfg.clock_period
        self.next = start + self.period - start % self.period
        self.start = start
        self.last = start
        self.end = end
        self.window = cfg.skip_frames - 1 - cfg.num_history_feature
        self.distance = cfg.approach_distance
        self.decisions = []
        self.slots = []
        self.deadlines = {}
        rows = entry[0].nonzero().cpu().tolist()
        for e, i in rows:
            if e > start:
                self.deadlines.setdefault(e + cfg.skip_frames - 2, []).append(i)

    def due(self, t, p, v, dt):
        if t == self.start or t == self.next:
            fire = True
        elif (
            self.next >= self.end
            or t - self.last <= self.window
            or t not in self.deadlines
        ):
            return False
        else:
            ids = self.deadlines[t]
            # Differentiate the existing population from the cohort released this step.
            # All positions and velocities here are from the current simulated state.
            r = p[0, ids, None] - p[0, None, :]
            u = v[0, ids, None] - v[0, None, :]
            tau = (-(r * u).sum(-1) / u.square().sum(-1).clamp_min(1e-8)).clamp(
                0, min(24, self.next - t) * dt
            )
            d2 = (r + tau[..., None] * u).square().sum(-1)
            d2[:, ids] = float("inf")
            fire = bool((d2 < self.distance**2).any())
            self.decisions.append((t, self.next, fire))
        if fire:
            self.slots.append(t)
            self.last = t
            if t != self.start:
                self.next += self.period
        return fire
