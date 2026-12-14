"""Represent a known periodic cache lifetime by its midpoint under constant velocity.

The current state is the only motion input. No simulation state is overwritten.
"""

import torch


def span(t, end, period, stride=0):
    if not 0 <= t < end or period <= 0 or stride < 0:
        raise ValueError("invalid cache interval")
    width = min(end - t, period - t % period)
    if stride:
        width = min(width, stride - t % stride)
    return width


def graph_position(p, v, t, end, period, dt):
    width = span(t, end, period)
    if width == 1:
        return p
    return torch.add(
        p,
        torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0),
        alpha=0.5 * (width - 1) * dt,
    )


def history_position(history, v, t, end, period, stride, dt):
    width = span(t, end, period, stride)
    if width == 1:
        return history
    # Translate all valid positions together. Keep padding and the shape of the path.
    shift = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(-2) * (
        0.5 * (width - 1) * dt
    )
    valid = (history != 0).any(-1, keepdim=True)
    p = history[..., :2] + torch.where(valid, shift, 0.0)
    return torch.cat((p, history[..., 2:]), -1)


def arms(cal):
    selection = cal["selection"]["choices"]
    out = {"full": cal["methods"]["full"]}
    for arm in ("fixed", "dual"):
        base = cal["methods"][selection[arm]["name"]]
        for center in ("off", "graph", "history", "both"):
            out[f"{arm}_{center}"] = dict(base, center=center)
    # Original maximum ages, alongside the two calibrated clocks.
    slow = cal["methods"][f"fixed{cal['period']}"]
    for center in ("off", "graph", "both"):
        out[f"original_period_{center}"] = dict(slow, center=center)
    return out
