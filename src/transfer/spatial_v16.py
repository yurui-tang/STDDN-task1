"""Full message passing on the actual SPDiff neighbours, for frozen FP32 weights."""

import torch
import torch.nn.functional as F


class Spatial:
    def __init__(self, net, shared, obstacle=False):
        self.net, self.shared, self.obstacle = net, shared, obstacle
        assert not net.training and net.emb.in_features == 19
        d = net.hid_dim
        self.layers = []
        for layer in net.gnn:
            proj = layer.f_e[0]
            assert proj.in_features == (1 if obstacle else 2) * d + 1
            self.layers.append(
                (
                    layer,
                    proj.weight[:, :d].contiguous(),
                    proj.weight[:, d:-1].contiguous(),
                    proj.weight[:, -1].contiguous(),
                )
            )
        v, a, t = net.emb.weight.split((8, 8, 3), 1)
        self.base = net.emb.bias + v @ net.encode_v.bias + a @ net.encode_a.bias
        self.motion = torch.cat((v @ net.encode_v.weight, a @ net.encode_a.weight), 1)
        self.time = t.contiguous()

    def __call__(self, context, emb):
        x = context[0]
        mask, idx = context[-2:]
        bs, n, k = idx.shape
        # Batch indexes the diffusion noise levels, with a common physical frame.
        assert not torch.is_grad_enabled() and x.dtype == torch.float32
        keep = mask.bool().unsqueeze(-1)

        def gather(z):
            return z.gather(
                1, idx.reshape(bs, n * k, 1).expand(-1, -1, z.shape[-1])
            ).view(bs, n, k, -1)

        p, v, a = x.split(2, -1)
        if self.shared:
            assert x.stride(0) == 0 or bs == 1
            m = torch.stack((v[:1].norm(dim=-1), a[:1].norm(dim=-1)), -1)
            h = F.linear(m, self.motion, self.base) + F.linear(emb, self.time)
        else:
            h = self.net.emb(
                torch.cat(
                    (
                        self.net.encode_v(v.norm(dim=-1, keepdim=True)),
                        self.net.encode_a(a.norm(dim=-1, keepdim=True)),
                        emb,
                    ),
                    -1,
                )
            )
        inv = (mask.sum(-1, keepdim=True) + 1e-6).reciprocal()
        for i, (layer, wi, wj, wr) in enumerate(self.layers):
            delta = (
                gather(context[1] if self.obstacle else p) - p.unsqueeze(2)
            ).masked_fill(~keep, 0)
            distance = delta.norm(dim=-1, keepdim=True)
            if self.shared:
                u = F.linear(h, wi, layer.f_e[0].bias).unsqueeze(2)
                if not self.obstacle:
                    u = u + gather(F.linear(h, wj))
                msg = F.silu(layer.f_e[2](F.silu(torch.addcmul(u, distance, wr))))
            else:
                terms = [h.unsqueeze(2).expand(-1, -1, k, -1)]
                if not self.obstacle:
                    terms.append(gather(h).masked_fill(~keep, 0))
                msg = layer.f_e(torch.cat(terms + [distance], -1))
            msg = msg.masked_fill(~keep, 0)
            # The original SPDiff model reuses input acceleration at every layer.
            # Only the hidden state of the final layer reaches the decoder.
            if i + 1 < len(self.layers):
                v = v + (layer.f_a(h) * a + (delta * layer.f_x(msg)).sum(2) * inv)
                p = p + v
            h = h + layer.f_h(torch.cat((h, msg.sum(2)), -1))
        return h
