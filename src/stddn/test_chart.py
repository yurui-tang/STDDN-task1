"""Verify the discrete response, the affine coordinates, and an explicit failure mode."""

import unittest
import torch
from chart_v12 import compile_chart, tree
from models.egnn import NetEGNN_hid2, NetEGNN_hid_obs2


class Charts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.x = torch.tensor([[1.2, 0.4, 2.0, 1.2, 0.4, 2.2, 2.0]], dtype=torch.double)

    def test_value_and_gradient_at_every_degree(self):
        for obs, g, k in [
            (False, NetEGNN_hid2(hid_dim=8, n_layers=2, cuda=False), 6),
            (True, NetEGNN_hid_obs2(hid_dim=8, n_layers=1, cuda=False), 5),
        ]:
            g = g.double().eval()
            table = compile_chart(g, k, obs)
            for j in range(k + 1):
                degree = self.x.new_tensor([[j]])

                def fn(x):
                    return tree(g, degree, x, obs)

                target = fn(self.x)
                torch.testing.assert_close(
                    table[j, :1] + self.x @ table[j, 1:], target, atol=1.0e-12, rtol=0
                )
                jac = torch.autograd.functional.jacobian(fn, self.x)[0, :, 0].T
                torch.testing.assert_close(table[j, 1:], jac, atol=1.0e-8, rtol=1.0e-6)
            self.assertEqual(float(table[0, 3:].abs().max()), 0.0)

    def test_same_degree_turn_can_expose_new_neighbor(self):
        from check_chart import reference

        g = NetEGNN_hid2(hid_dim=8, n_layers=2, cuda=False).double().eval()
        tab = compile_chart(g, 6)
        params = (tab, 6, 0.0007963267107332633, 4.0)
        p = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]]], dtype=torch.double)
        v = torch.tensor([[[1.0, 0.0], [0.1, 0.0], [0.0, 2.0]]], dtype=torch.double)
        x = reference(p, v, v * 0, p, params)
        v[0, 0] = v.new_tensor([0.0, 1.0])
        y = reference(p, v, v * 0, p, params)
        self.assertEqual(x[2][0, 0], y[2][0, 0])
        torch.testing.assert_close(x[1][0, 0], y[1][0, 0])
        self.assertFalse(torch.allclose(x[0][0, 0], y[0][0, 0]))

    def test_reference_degree_zero_real_network(self):
        from check_chart import reference

        g = NetEGNN_hid2(hid_dim=8, n_layers=2, cuda=False).double().eval()
        p = torch.zeros(1, 1, 2, dtype=torch.double)
        v = p.clone()
        v[..., 0] = 1.2
        a = p.clone()
        a[..., 0] = 0.4
        h, _, d, ids, mask = reference(
            p, v, a, p, (compile_chart(g, 6), 6, 0.0007963267107332633, 4.0)
        )
        self.assertEqual(int(d), 0)
        t = p.new_tensor([[[0.0, 0.0, 1.0]]])
        y = g([torch.cat([p, v, a], -1), mask.double(), ids], t, trim_terminal=True)
        torch.testing.assert_close(y, h, atol=1.0e-12, rtol=0.0)
