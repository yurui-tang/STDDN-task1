import random
import unittest
from types import SimpleNamespace

from refresh_clock import schedule


class ClockTest(unittest.TestCase):
    def test_budgets_and_prefixes(self):
        rng = random.Random(777)
        for p in (1, 6, 16, 24, 64):
            for start in (0, 7, 25, 381):
                n = start + 141
                events = [rng.randrange(4) == 0 for _ in range(n)]
                fixed = schedule("fixed", None, start, n, p)
                self.assertEqual(
                    fixed, {start} | {t for t in range(start + 1, n) if t % p == 0}
                )
                for mode in ("budget", "balanced", "capped", "deadline"):
                    actual = schedule(mode, events, start, n, p)
                    if mode in ("budget", "balanced"):
                        self.assertEqual(len(actual), len(fixed))
                        self.assertTrue(
                            all(a <= b for a, b in zip(sorted(actual), sorted(fixed)))
                        )
                    else:
                        for e in range(start + 1, n - 23):
                            if events[e]:
                                self.assertTrue(
                                    any(e + 7 <= q <= e + 23 for q in actual)
                                )
                    for k in range(start + 1, n, 19):
                        other = events[:k] + [not x for x in events[k:]]
                        self.assertEqual(
                            {q for q in actual if q < k},
                            {q for q in schedule(mode, other, start, n, p) if q < k},
                        )

    def test_entry_is_not_observation(self):
        import torch
        from models.st_model import _new_pedestrian_flags, _observation_flags

        x = SimpleNamespace(
            mask_p=torch.tensor([0, 1, 1, 1, 0, 1, 1]).reshape(1, -1, 1),
            mask_p_pred=torch.tensor([0, 0, 0, 1, 0, 0, 0]).reshape(1, -1, 1),
        )
        rises = _new_pedestrian_flags(x)
        self.assertEqual(rises.flatten().tolist(), [0, 1, 0, 0, 0, 1, 0])
        self.assertIs(_observation_flags(x, SimpleNamespace(), rises), rises)
        self.assertEqual(
            _observation_flags(x, SimpleNamespace(observation_mode="window"), rises)
            .flatten()
            .tolist(),
            [0, 1, 1, 0, 0, 1, 1],
        )

    def test_missing_goal_vs_recorded(self):
        import torch
        from target_refresh import TargetRefreshController

        for remember in (False, True):
            ctl = TargetRefreshController(
                policy="risk_budget_global_feature_sparse",
                risk_check_interval=2,
                max_cache_age=24,
                position_error_budget=0.001,
                time_step=0.08,
            )
            x = torch.zeros(1, 1, 2)
            g = x + 1
            active = torch.ones(1, 1, dtype=torch.bool)
            ctl.record_refresh(0, x, x, x, active, goal_force=g if remember else None)
            _, refresh = ctl.risk_budget_refresh_mask(
                2,
                x,
                x,
                x,
                g,
                ~active,
                torch.zeros(1, 1, 1, dtype=torch.long),
                torch.zeros(1, 1, 1, dtype=torch.bool),
            )
            self.assertEqual(refresh, not remember)


if __name__ == "__main__":
    unittest.main()
