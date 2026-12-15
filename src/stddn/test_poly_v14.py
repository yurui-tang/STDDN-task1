"""Independent Taylor and permutation checks for heterogeneous, odd and empty graphs."""

import unittest
import torch
from models.egnn import NetEGNN_hid2
from poly_v14 import CENTER, PAIRS, COV, compile_poly, expanded
from chart_v12 import compile_chart


def lift(own, z, mask, center=CENTER):
    k = mask.sum(-1).long()

    def avg(x):
        return (
            x.masked_fill(~mask.bool()[..., None], 0.0).sum(-2)
            / k.clamp_min(1)[..., None]
        )

    m = avg(z)
    x = torch.cat([own, m], -1) - own.new_tensor(center)
    c = z - m.unsqueeze(-2)
    mean = torch.stack([x[..., i] * x[..., j] for i, j in PAIRS], -1)
    cross = avg(torch.stack([c[..., i] * c[..., j] for i, j in COV], -1))
    return torch.cat([torch.ones_like(k[..., None], dtype=x.dtype), x, mean, cross], -1)


class PolynomialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(746)
        cls.g = NetEGNN_hid2(hid_dim=8, n_layers=2, cuda=False).double().eval()
        cls.tab = compile_poly(cls.g, 6)
        cls.c = torch.tensor(CENTER, dtype=torch.double)

    def test_constant_and_first_derivative(self):
        old = compile_chart(self.g, 6)
        torch.testing.assert_close(
            self.tab[:, 0], old[:, 0] + self.c @ old[:, 1:], rtol=1e-8, atol=1e-10
        )
        torch.testing.assert_close(self.tab[:, 1:8], old[:, 1:], rtol=1e-5, atol=1e-7)
        self.assertEqual(self.tab[:2, 36:].abs().max().item(), 0)

    def test_second_directional_derivative_actual_k_edges(self):
        for k in range(1, 7):
            own = self.c[:2].view(1, 2)
            z = self.c[2:].expand(1, k, 5)
            d = torch.randn_like(z)
            u = torch.randn_like(own)

            def true(t):
                return expanded(self.g, float(k), own + t * u, z + t * d)

            def approx(t):
                return (
                    lift(own + t * u, z + t * d, torch.ones_like(z[..., 0]))
                    @ self.tab[k]
                )

            def second(fn):
                jac = torch.autograd.functional.jacobian
                return jac(
                    lambda t: jac(fn, t, create_graph=True), self.c.new_zeros(())
                )

            torch.testing.assert_close(
                second(true), second(approx), atol=2e-6, rtol=2e-4
            )

    def test_permutation_and_missing_slot(self):
        z = torch.randn(5, 6, 5, dtype=torch.double)
        mask = torch.arange(6)[None, :] < torch.arange(5)[:, None]
        x = torch.randn(5, 2, dtype=torch.double)
        y = lift(x, z, mask)
        z[~mask] = float("nan")
        torch.testing.assert_close(lift(x, z.flip(1), mask.flip(1)), y)

    def test_only_joint_change_can_separate_swapped_pairs(self):
        z = self.c[2:].repeat(1, 2, 1)
        z[0, :, 0] += torch.tensor([0.5, -0.5])
        z[0, :, 1] += torch.tensor([0.2, -0.2])
        w = z.clone()
        w[0, :, 1] = z[0, :, 1].flip(0)

        def feature(z):
            return lift(self.c[None, :2], z, torch.ones(1, 2))

        diff = feature(z) - feature(w)
        self.assertLess(diff[:, :36].abs().max(), 1e-9)
        self.assertEqual(int((diff[:, 36:].abs() > 1e-9).sum()), 1)
        self.assertGreater((diff @ self.tab[2]).norm(), 1e-9)
