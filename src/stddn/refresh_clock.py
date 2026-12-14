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
