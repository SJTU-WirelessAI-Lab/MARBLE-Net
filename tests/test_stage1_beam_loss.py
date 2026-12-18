import math
import unittest

import torch

from wcnc_utils import stage1_beam_loss


class Stage1BeamLossTest(unittest.TestCase):
    def test_equal_total_power_prefers_balanced_subcarriers(self):
        # Both rows sum to 4 in linear units. Their products differ.
        power = torch.tensor([[1., 3.], [2., 2.]], dtype=torch.float64)
        db = 10 * power.log10()
        uneven = stage1_beam_loss(db[:1])
        balanced = stage1_beam_loss(db[1:])
        self.assertLess(balanced.item(), uneven.item())
        self.assertAlmostEqual(uneven.item(), -10 * math.log10(3))
        self.assertAlmostEqual(balanced.item(), -10 * math.log10(4))

    def test_sum_over_frequency_mean_over_batch(self):
        db = torch.tensor([[-30., -50., -20.], [-60., -25., -15.]],
                          requires_grad=True)
        loss = stage1_beam_loss(db)
        self.assertEqual(loss.item(), 100.)
        self.assertEqual(stage1_beam_loss(db.repeat(2, 1)).item(), 100.)
        self.assertEqual(stage1_beam_loss(db.repeat(1, 2)).item(), 200.)
        loss.backward()
        torch.testing.assert_close(db.grad, torch.full_like(db, -0.5))
