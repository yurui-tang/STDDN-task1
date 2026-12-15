"""History-only refresh and controlled extrapolation of the pedestrian branch."""

import torch
from chart_v12 import LocalGraph
from poly_v14 import Polynomial


class FreeGraph(Polynomial):
    """No spatial network calls, including the initial frame. Only history is refreshed."""

    history_only = True

    def __init__(self, net, cfg, p, obs, mode):
        super().__init__(net, cfg, p, obs, "plain")
        self.net = net
        self.use_old = self.variant == "freefirst"
        self.variant = "unanchored"
        self.direct = cfg.direct_lstm

    def advance(self, history, p, v, a, refresh):
        y = [
            (LocalGraph.spatial if self.use_old else Polynomial.spatial)(
                self, p, v, a, i
            )
            for i in range(len(self.tables))
        ]
        if self.direct:
            h = self.proxy(history.flatten(-2))
        else:
            estimate = self.proxy(history.flatten(-2))
            if refresh:
                net = self.net
                x = net.dropout1(net.relu1(net.history_encoder(history)))
                _, (last, _) = net.history_LSTM(x.flatten(0, 1))
                h = net.lstm_output(last.view(*history.shape[:2], -1))
                self.base.copy_(h - estimate)
            else:
                h = estimate + self.base
        return torch.cat(([h] + y if self.first else y + [h]), -1)


class Extrapolate(LocalGraph):
    """Temporal secant or local input-norm-scaled secant, only for pedestrian features."""

    def __init__(self, net, cfg, p, obs, mode):
        super().__init__(net, cfg, p, obs, mode)
        self.temporal = cfg.control == "secant"
        self.last = torch.zeros_like(self.residual[0])
        self.diff = torch.zeros_like(self.last)
        self.stats = p.new_zeros((p.shape[1], 8))
        self.mag = p.new_zeros((p.shape[1], 1))
        self.age = p.new_zeros(1)
        self.gap = p.new_zeros(1)
        self.valid = torch.zeros_like(self.mag, dtype=torch.bool)

    def spatial(self, p, v, a, i, exact=None):
        if i:
            return super().spatial(p, v, a, i, exact)
        if not self.temporal:
            import triton
            from chart_kernel import _moments

            _, k, c, r = self.tables[i]
            n = p.size(1)
            s = torch.zeros_like(self.stats)
            ids = torch.empty(n, k, dtype=torch.int32, device=p.device)
            b = max(32, triton.next_power_of_2(n))
            _moments[(n,)](
                p,
                v,
                a,
                p,
                s,
                ids,
                n,
                n,
                b,
                k,
                c,
                r * r,
                False,
                num_warps=1 if b <= 256 else 4,
            )
            s[:, 7] = (s[ids.clamp_min(0).long(), 0] * (ids >= 0)).sum(1) / s[
                :, 0
            ].clamp_min(1)
            s.nan_to_num_()
            mag = (s - self.stats).norm(dim=-1, keepdim=True)
        self.age.add_(1)
        if exact is not None:
            ok = p[0, :, :1].isfinite()
            self.diff.copy_(torch.where(self.valid & ok, exact - self.last, 0.0))
            self.valid.copy_(ok)
            self.last.copy_(exact.nan_to_num())
            self.gap.copy_(self.age)
            self.age.zero_()
            if not self.temporal:
                self.stats.copy_(s)
                self.mag.copy_(mag)
            return exact
        scale = (
            self.age / self.gap
            if self.temporal
            else (mag / self.mag.clamp_min(1e-6)).clamp_max(2.0)
        )
        return self.last + scale * self.diff
