"""CPU invariants for the state decision and selection protocol."""

import unittest
import numpy as np
from state_clock_v7 import StateClock, Rule
from protocol_v7 import pool, select, frozen


class Decisions(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0.0, 0.0, 1.0, 0.0], [2.0, 0.0, -1.0, 0.0]])
        self.rule = Rule(12, 8, 1.0)

    def test_translation_and_encounter(self):
        clock = StateClock(self.rule, 0, {})
        self.assertEqual(clock.decide(0, self.x), "joint")
        self.assertEqual(clock.decide(4, self.x + [1.0, 0.0, 0.0, 0.0]), "history")
        self.assertEqual(clock.last_g, 0)
        converge = self.x.copy()
        converge[:, 0] = 1.0
        self.assertEqual(clock.decide(8, converge), "joint")
        self.assertEqual((clock.last_g, clock.last_h), (8, 8))
        self.assertEqual(clock.decide(9, converge), "reuse")

    def test_release_empty_and_expiry(self):
        clock = StateClock(self.rule, 0, {3: [0]})
        clock.decide(0, self.x)
        self.assertTrue(clock.check(3))
        self.assertEqual(clock.decide(3, self.x), "history")
        self.assertTrue(clock.check(11))
        self.assertEqual(clock.decide(11, self.x), "history")
        self.assertEqual(clock.decide(12, np.full_like(self.x, np.nan)), "empty")
        self.assertEqual(clock.decide(16, self.x), "joint")

    def test_future_events_have_no_effect_on_prefix(self):
        def run(events):
            clock = StateClock(self.rule, 0, events)
            for t in range(31):
                if clock.check(t):
                    clock.decide(t, self.x)
            return clock.log

        self.assertEqual(run({9: [0]}), run({9: [0], 31: [1], 45: [0]}))

    def test_selection_prefers_feasibility(self):
        methods = pool(24)
        m = {k: dict(drift=1.0, mae=0.5, coverage=0.9) for k in methods}
        m["fixed24"].update(drift=0.02, coverage=0.86)
        m["fixed8"].update(drift=0.03, mae=0.55)
        m["fixed6"]["drift"] = 0.01
        rec = dict(
            period=24,
            methods=methods,
            metrics=m,
            samples=[
                dict(method=k, round=0, seconds=1.1 if k == "fixed6" else 1.0)
                for k in methods
            ],
        )
        chosen = select(rec)["choices"]
        self.assertNotIn(chosen["fixed"]["name"], ("fixed6", "fixed8", "fixed24"))
        self.assertFalse(frozen(rec)["ages"]["motion"])
        self.assertFalse(frozen(rec)["ages"]["event"])


if __name__ == "__main__":
    unittest.main()
