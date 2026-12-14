"""Online STDDN admission of history-only and joint refreshes (batch one)."""

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Rule:
    # g and h are maximum ages, in simulation ticks. Scale is in metres.
    g: int
    h: int
    scale: float
    step: int = 4
    event: bool = True
    motion: bool = True

    def __post_init__(self):
        if min(self.g, self.h, self.step) < 1 or not 0 < self.scale < math.inf:
            raise ValueError("invalid refresh rule")


class StateClock:
    """Observations only create deadlines once their entry has happened.

    The runtime receives a row of live rollout state only at a check. Neither
    future coordinates nor learned model outputs from alternate branches enter
    the decision. A joint call already includes current history.
    """

    def __init__(self, rule, start, releases):
        self.rule = rule
        self.start = start
        self.releases = releases
        self.last_g = self.last_h = None
        self.log = []

    def check(self, t):
        return (
            t == self.start
            or (t - self.start) % self.rule.step == 0
            or (self.rule.event and t in self.releases)
            or (
                self.last_g is not None
                and (t - self.last_g == self.rule.g or t - self.last_h == self.rule.h)
            )
        )

    def decide(self, t, x):
        # x contains [x,y,vx,vy,...]. A new array is supplied for each tick.
        ok = np.isfinite(x[:, 0]) & np.isfinite(x[:, 1])
        event = self.releases.get(t, ()) if self.rule.event else ()
        pending = bool(event) and ok[list(event)].any().item()
        h = g = 0.0
        if not ok.any():
            action = "empty"
        elif self.last_g is None or t - self.last_g >= self.rule.g:
            action = "joint"
        else:
            if self.rule.motion:
                ids = np.flatnonzero(ok)
                live = x[ids, :4]
                # History depends on individual motion, including changes of velocity.
                delta = live - self.history[ids]
                drift = (delta[:, :2] ** 2).sum(1) + 0.16 * (delta[:, 2:] ** 2).sum(1)
                h = math.sqrt(float(np.where(np.isfinite(drift), drift, 0.0).mean()))
                # For the social branch use changes of pairwise separation vectors,
                # not absolute translation. Weight close encounters more strongly.
                if len(ids) > 1 and t - self.last_g >= self.rule.g // 3:
                    p = live[:, :2]
                    r = p[:, None, :] - p[None, :, :]
                    w = 1.0 / (1.0 + (r * r).sum(2) / 4.0)
                    move = p - self.graph[ids]
                    rel = move[:, None, :] - move[None, :, :]
                    risk = (rel * rel).sum(2)
                    risk = np.where(np.isfinite(risk), risk, 1.0) * w
                    np.fill_diagonal(risk, 0.0)
                    g = math.sqrt(float(risk.max()))
            if g >= self.rule.scale:
                action = "joint"
            elif pending or t - self.last_h >= self.rule.h or h >= self.rule.scale / 2:
                action = "history"
            else:
                action = "reuse"
        if action == "joint":
            self.graph = x[:, :2].copy()
            self.last_g = t
        if action in ("joint", "history"):
            self.history = x[:, :4].copy()
            self.last_h = t
        self.log.append((t, action, g, h, pending))
        return action


def make_state_clock(settings, entry, start, observed):
    rule = Rule(**settings)
    releases = {}
    if rule.event:
        # The existing recorded stream exposes all entry flags in one transfer.
        # The decision at t uses only entries from t-observed+1, never future ones.
        for e, i in entry[0].nonzero().cpu().tolist():
            if e + observed - 1 > start:
                releases.setdefault(e + observed - 1, []).append(i)
    return StateClock(rule, start, releases)
