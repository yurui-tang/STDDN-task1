"""Split EGNN receiver updates from per-edge aggregation in the frozen backbone."""

import torch


class Receiver:
    def __init__(self, net, n, like, batch=1):
        self.net = net
        self.buffers = [like.new_zeros((batch, n, net.hid_dim)) for _ in net.gnn]
        self.hooks = []
        self.recording = True
        # Read the summed messages directly at the input to the unchanged node MLP.
        for layer, buf in zip(net.gnn, self.buffers):

            def store(module, args, buf=buf):
                if self.recording:
                    buf.copy_(args[0][..., self.net.hid_dim :])

            self.hooks.append(layer.f_h.register_forward_pre_hook(store))

    def close(self):
        for h in self.hooks:
            h.remove()

    def current(self, v, a, time):
        g = self.net
        vec = torch.cat(
            (
                g.encode_v(v.norm(dim=-1, keepdim=True)),
                g.encode_a(a.norm(dim=-1, keepdim=True)),
                time,
            ),
            -1,
        )
        h = g.emb(vec)
        self.recording = False
        try:
            for layer, m in zip(g.gnn, self.buffers):
                h = h + layer.f_h(torch.cat((h, m), -1))
        finally:
            self.recording = True
        return h


class Messages:
    def __init__(self, net, n, like, mode, proxy):
        self.mode = mode
        self.net = net
        self.proxy = proxy
        self.first = hasattr(net, "has_obstacles")
        self.ped = Receiver(net.egnn, n, like)
        self.obs = (
            Receiver(net.egnn_obs, n, like)
            if getattr(net, "has_obstacles", False)
            else None
        )
        self.h = like.new_empty(1, n, net.lstm_output.out_features)
        self.base = self.h.clone()

    def close(self):
        self.ped.close()
        if self.obs is not None:
            self.obs.close()

    def anchor(self, rep, history):
        assert (len(rep) == 4) == self.first
        self.h.copy_(rep[0] if self.first else rep[1])
        if self.mode in ("joint", "temporal"):
            self.base.copy_(self.proxy(history.flatten(-2)))

    def current(self, history, v, a, time, static):
        h = self.h
        if self.mode in ("joint", "temporal"):
            h = h + (self.proxy(history.flatten(-2)) - self.base)
        elif self.mode == "direct":
            h = self.proxy(history.flatten(-2))
        elif self.mode == "oracleh":
            from transport_v8 import codes

            h = codes(self.net, history.flatten(0, 1)).unsqueeze(0)
        if self.mode == "temporal":
            d = h.shape[-1]
            if self.first:
                return torch.cat((h, static[..., d:]), -1)
            return torch.cat((static[..., :-d], h), -1)
        ped = self.ped.current(v, a, time)
        if not self.first:
            return torch.cat((ped, h), -1)
        return torch.cat(
            [h, ped] + ([] if self.obs is None else [self.obs.current(v, a, time)]), -1
        )
