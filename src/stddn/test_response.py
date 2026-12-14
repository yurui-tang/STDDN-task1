"""CPU tests using the real pedestrian and obstacle layers. No dataset or GPU required."""

import unittest
import torch
from models.egnn import NetEGNN_hid2, NetEGNN_hid_obs2
from message_v10 import Receiver
from response_v11 import Tangent


class Check(unittest.TestCase):
    @torch.no_grad()
    def test_receiver_and_derivative(self):
        torch.manual_seed(831)
        for obs in (True, False):
            for batch, layers in ((1, 1), (1, 2), (3, 3)):
                for alive in (0.0, 0.5, 1.0):
                    g = (
                        (NetEGNN_hid_obs2 if obs else NetEGNN_hid2)(
                            hid_dim=8, n_layers=layers, cuda=False
                        )
                        .double()
                        .eval()
                    )
                    state = torch.randn(batch, 7, 6, dtype=torch.double)
                    t = torch.randn(batch, 7, 3, dtype=torch.double)
                    mask = (torch.rand(batch, 7, 3) < alive).double()
                    ctx = [state, mask, torch.randint(7, mask.shape)]
                    if obs:
                        ctx.insert(1, torch.randn(batch, 7, 2, dtype=torch.double))
                    r = Receiver(g, 7, state, batch=batch)
                    tangent = Tangent(g)
                    try:
                        ref = g(ctx, t, trim_terminal=True)
                        j = tangent.jac.clone()
                        tangent.close()
                        before = [m.clone() for m in r.buffers]
                        v, a = state[..., 2:4], state[..., 4:6]
                        torch.testing.assert_close(
                            r.current(v, a, t), ref, rtol=0, atol=0
                        )
                        for k, u in enumerate((v, a)):
                            step = 1.0e-5
                            eps = step * u / u.norm(dim=-1, keepdim=True)

                            def approx(s):
                                return (
                                    r.current(v + s * eps, a, t)
                                    if k == 0
                                    else r.current(v, a + s * eps, t)
                                )

                            diff = (approx(1) - approx(-1)) / (2 * step)
                            torch.testing.assert_close(
                                diff, j[..., k, :], atol=1.0e-8, rtol=1.0e-6
                            )
                        for a, b in zip(before, r.buffers):
                            self.assertTrue(torch.equal(a, b))
                    finally:
                        tangent.close()
                        r.close()
                    self.assertEqual(
                        sum(len(m._forward_pre_hooks) for m in g.modules()), 0
                    )


if __name__ == "__main__":
    unittest.main()
