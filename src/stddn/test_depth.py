"""CPU regression tests for the shortcuts used at STDDN inference."""
import itertools
import unittest

import torch
from data.data import Pedestrians
from models.depth import SingleFramePedestrians
from models.egnn import NetEGNN_hid2, NetEGNN_hid_obs2
from target_refresh import TargetRefreshController


class DepthTests(unittest.TestCase):
    @torch.no_grad()
    def test_last_layer(self):
        torch.manual_seed(777)
        for obstacle, layers in itertools.product((False, True), (1, 2, 3)):
            network = NetEGNN_hid_obs2 if obstacle else NetEGNN_hid2
            net = network(hid_dim=8, n_layers=layers, cuda=False).eval()
            for pattern in ('empty', 'mixed', 'full'):
                state = torch.randn(1, 12, 6)
                time = torch.randn(1, 12, 3)
                mask = (torch.rand(1, 12, 4) > 0.5).float()
                if pattern != 'mixed':
                    mask.fill_(float(pattern == 'full'))
                ctx = [state, mask, torch.randint(0, 12, mask.shape)]
                if obstacle:
                    ctx.insert(1, torch.randn(1, 12, 2))
                reference = net(ctx, time)
                hooks = []
                def observe(*args):
                    hooks.append(1)
                handle = net.gnn[-1].f_x.register_forward_hook(observe)
                actual = net(ctx, time, trim_terminal=True)
                handle.remove()
                self.assertFalse(hooks)
                torch.testing.assert_close(reference, actual, rtol=0, atol=0, equal_nan=True)

    def test_one_frame(self):
        v = torch.tensor([[[[0.,0.],[1.,-2.],[-4.,3.],[float('nan'),1.]]]])
        torch.testing.assert_close(Pedestrians.get_heading_direction(v),
                                   SingleFramePedestrians.get_heading_direction(v),
                                   atol=0, rtol=0, equal_nan=True)
        with self.assertRaises(ValueError):
            SingleFramePedestrians.get_heading_direction(v.expand(-1, 2, -1, -1))

    def test_expiry_and_event_window(self):
        for policy in ('risk_budget_global_feature_sparse', 'risk_budget_feature_sparse'):
            c = TargetRefreshController(policy=policy, risk_check_interval=3,
                                        max_cache_age=7, event_batch_interval=10)
            self.assertFalse(c.global_expiry_due(99))
            c.global_last_refresh_step = 4
            self.assertFalse(c.global_expiry_due(12))  # window still closed
            self.assertFalse(c.global_expiry_due(14))  # between scheduled checks
            self.assertEqual(c.global_expiry_due(15), 'global' in policy)

    def test_expiry_matches_full_controller(self):
        # Every combination of returning, absent and new pedestrians, including an empty scene.
        for initial, active in itertools.product(range(1, 8), range(8)):
            c = TargetRefreshController(policy='risk_budget_global_feature_sparse',
                risk_check_interval=4, max_cache_age=6, event_batch_interval=8)
            def bits(value):
                return torch.tensor([[(value >> i) & 1 for i in range(3)]], dtype=torch.bool)
            zeros = torch.zeros(1, 3, 2)
            c.record_refresh(4, zeros, zeros, zeros, bits(initial))
            self.assertTrue(c.global_expiry_due(12))
            p = zeros.masked_fill(~bits(active).unsqueeze(-1), float('nan'))
            mask, refresh = c.risk_budget_refresh_mask(12, p, zeros, zeros, zeros,
                bits(active) & ~bits(initial), torch.zeros(1,3,1,dtype=torch.long), torch.zeros(1,3,1))
            self.assertTrue(torch.equal(mask, bits(active)))
            self.assertEqual(refresh, bool(active))


if __name__ == '__main__':
    unittest.main()
