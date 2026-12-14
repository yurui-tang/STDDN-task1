import unittest
import torch
from interval_v7 import graph_position, history_position, span


class Centering(unittest.TestCase):
    def test_schedules_include_first_and_last_partial_intervals(self):
        self.assertEqual(span(25, 80, 24), 23)
        self.assertEqual(span(25, 80, 24, 4), 3)
        self.assertEqual(span(72, 76, 24, 8), 4)
        self.assertEqual(span(48, 80, 24, 8), 8)
        self.assertEqual(span(47, 80, 24, 8), 1)

    def test_constant_velocity_mean_without_state_mutation(self):
        p = torch.tensor([[[1.0, 2.0], [float("nan"), float("nan")]]])
        v = torch.tensor([[[1.0, -2.0], [0.0, 1.0]]])
        old = p.clone()
        expected = torch.stack([p + i * 0.08 * v for i in range(12)]).mean(0)
        torch.testing.assert_close(
            graph_position(p, v, 12, 50, 12, 0.08), expected, equal_nan=True
        )
        torch.testing.assert_close(old, p, equal_nan=True)
        self.assertIs(graph_position(p, v, 1, 10, 1, 0.08), p)

    def test_history_preserves_differences_padding_and_features(self):
        x = torch.tensor(
            [
                [
                    [
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                        [2.0, 1.0, 3.0, 4.0, 5.0, 6.0],
                    ]
                ]
            ]
        )
        v = torch.tensor([[[1.0, -1.0]]])
        old = x.clone()
        shifted = history_position(x, v, 0, 12, 12, 4, 0.08)
        torch.testing.assert_close(shifted[..., 0, :], x[..., 0, :])
        torch.testing.assert_close(shifted[..., 2:], x[..., 2:])
        torch.testing.assert_close(
            shifted[..., 1:, :2], x[..., 1:, :2] + 0.12 * v.unsqueeze(-2)
        )
        torch.testing.assert_close(x, old)
        self.assertIs(history_position(x, v, 3, 12, 12, 4, 0.08), x)


if __name__ == "__main__":
    unittest.main()
