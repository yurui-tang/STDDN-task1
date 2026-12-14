"""CPU regressions for differentiable per-forward projection reuse."""

from types import SimpleNamespace
import unittest
import torch
from models.training_reuse import reuse_training_state


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.temp = torch.nn.Parameter(torch.tensor(2.0))

    def position_to_grid_probs(self, x):
        return self.temp * x.square()

    def get_heading_direction(self, v):
        return v


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.ode = Projection()
        self.model = SimpleNamespace(odefunc=self.ode)

    def test_autograd_and_scope(self):
        x = torch.tensor([3.0], requires_grad=True)
        with reuse_training_state(self.model) as stats:
            a = self.ode.position_to_grid_probs(x)
            b = self.ode.position_to_grid_probs(x)
            self.assertIs(a, b)
        self.assertEqual(stats, dict(requests=2, projections=1))
        (a + 2 * b).sum().backward()
        self.assertEqual(x.grad.item(), 36.0)
        self.assertEqual(self.ode.temp.grad.item(), 27.0)
        with torch.no_grad():
            self.ode.temp.add_(1.0)
        with reuse_training_state(self.model):
            self.assertEqual(self.ode.position_to_grid_probs(x).item(), 27.0)

    def test_inplace_and_rollback(self):
        x = torch.tensor([3.0])
        with self.assertRaisesRegex(ValueError, "Single-frame"):
            with reuse_training_state(self.model) as stats:
                self.ode.position_to_grid_probs(x)
                x.add_(1.0)
                self.assertEqual(self.ode.position_to_grid_probs(x).item(), 32.0)
                self.assertEqual(stats["projections"], 2)
                self.ode.get_heading_direction(torch.zeros(1, 2, 1, 2))
        self.assertNotIn("position_to_grid_probs", vars(self.ode))
        self.assertNotIn("get_heading_direction", vars(self.ode))


if __name__ == "__main__":
    unittest.main()
