"""Small offline unit tests. No external files, checkpoints or GPU are needed."""
import unittest, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from audit_v20 import short, behavior

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/stddn"))
from quotient_v19 import compile_heads, block, project, use_heads


class Theory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_visible_equivalence(self):
        for first in [True, False]:
            net = nn.Module()
            net.config = SimpleNamespace(context_dim=12)
            if first:
                net.has_obstacles = True
            net.lstm_output = nn.Linear(6, 8).double()
            net.concat_ped1 = nn.Linear(15, 3).double()
            student = nn.Linear(9, 8).double()
            student.bias.data.add_(70.0)
            h0 = net.lstm_output
            fc = net.concat_ped1
            off, wh = block(net)
            self.assertEqual(off, 0 if first else 4)
            heads = compile_heads(net)
            skinny = project(wh, student)
            skinny.bias.zero_()
            state, x, y, z = (
                torch.randn(21, n, dtype=torch.float64) for n in [6, 9, 9, 7]
            )

            def decode(a):
                return net.concat_ped1(torch.cat((z[:, :off], a, z[:, off:]), 1))

            full = decode(h0(state) + student(x) - student(y))
            anchor = decode(h0(state))
            with self.assertRaisesRegex(RuntimeError, "exit"):
                with use_heads(net, heads):
                    reduced = decode(net.lstm_output(state) + skinny(x) - skinny(y))
                    torch.testing.assert_close(full, reduced, rtol=0, atol=1e-12)
                    torch.testing.assert_close(
                        anchor, decode(net.lstm_output(state)), rtol=0, atol=1e-12
                    )
                    raise RuntimeError("exit")
            self.assertIs(net.lstm_output, h0)
            self.assertIs(net.concat_ped1, fc)

    def test_residual_gate(self):
        # Positive correlation alone is insufficient: a large anchor error can hurt.
        x = torch.arange(1.0, 11.0)
        y = 3 * x
        a = x @ x
        b = y @ y
        c = x @ y
        self.assertEqual((x - y) @ (x - y), a + b - 2 * c)
        self.assertGreater(c, 0)
        self.assertLess(2 * c, b)
        self.assertGreater((x - y) @ (x - y), a)
        self.assertAlmostEqual(float(c / b), 1 / 3, 6)

    def test_delayed_position(self):
        da = torch.randn(7, 2, dtype=torch.double)
        dt = 0.08
        p = v = a = da.new_zeros(2)
        for t in range(1, 10):
            p, v, a = p + v * dt, v + a * dt, da[t - 1] if t <= 7 else a * 0
        torch.testing.assert_close(
            p, dt**2 * (torch.arange(7, 0, -1, dtype=da.dtype) @ da)
        )

    def test_relu_crossing(self):
        b = torch.tensor([-1.0, 1.0, 1.0])
        d = torch.tensor([2.0, -3.0, 2.0])
        w = torch.randn(2, 3)
        exact = w @ ((b + d).relu() - b.relu())
        linear = w @ ((b > 0) * d)
        self.assertFalse(torch.allclose(exact, linear))
        self.assertTrue((exact.abs() <= w.abs() @ d.abs()).all())

    def test_long_runs(self):
        keys = np.r_[np.arange(25), np.arange(30, 56), np.arange(100, 103)]
        np.testing.assert_equal(short(keys), np.r_[np.arange(25), np.arange(100, 103)])

    def test_common_support(self):
        p = np.zeros((5, 3, 2))
        p[:, :, 0] = [0, 0.5, 1.5]
        b = p.copy()
        b[0, 1, 0] = 0.49
        b[1, 2] = np.nan
        rows = list(
            behavior({"live": p, "b": b}, np.ones(p.shape[:2], bool), "check", "toy")
        )
        row = next(
            x
            for x in rows
            if x["method"] == "b" and x["rule"] == "all" and x["radius"] == 0.5
        )
        self.assertEqual(
            (row["pairs"], row["xor"], row["added"], row["margin_ge_1mm"]),
            (13, 1, 1, 0),
        )


if __name__ == "__main__":
    unittest.main()
