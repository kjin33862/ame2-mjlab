"""Optional foot-clearance penalty (mdp/clearance.py): AR025's one-sided cost on the critic scan."""
import unittest

import torch

from ame2_mjlab.mdp import clearance as cl


class ClearanceTest(unittest.TestCase):
    def hits(self):
        # a 5 cm grid of hits: floor z=0 for x < 0.5, a 0.1 m step for x >= 0.5, one void at (1.0, 0)
        g = torch.arange(-1.0, 2.0+1e-6, 0.05)
        x, y = torch.meshgrid(g, g, indexing='ij')
        z = 0.1*(x >= 0.5-1e-6).float()
        hit = torch.stack([x, y, z], -1).reshape(1, -1, 3)
        valid = torch.ones(1, hit.shape[1], dtype=torch.bool)
        valid[0, ((hit[0, :, 0]-1.0).abs() < 1e-6) & (hit[0, :, 1].abs() < 1e-6)] = False
        return hit, valid

    def test_ground_under(self):
        hit, valid = self.hits()
        pts = torch.tensor([[[0.0, 0.0], [0.47, 0.0], [5.0, 5.0]]])
        g = cl.ground_under(pts, hit, valid)
        self.assertAlmostEqual(g[0, 0].item(), 0.0, places=6)
        self.assertAlmostEqual(g[0, 1].item(), 0.1, places=6)          # the step edge is within 6 cm: highest
        self.assertTrue(torch.isnan(g[0, 2]))                          # outside the scan
        g = cl.ground_under(torch.tensor([[[1.0, 0.0]]]), hit, valid, radius=0.01)
        self.assertTrue(torch.isnan(g[0, 0]))                          # void: no valid hit

    def test_one_sided_cost(self):
        ground = torch.tensor([[0.0, 0.0, 0.0, float('nan')]])
        z = torch.tensor([[0.02, 0.15, 0.02, 0.0]])
        v = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [0.0, 0.0], [3.0, 0.0]]])
        # 0.08 * 1 (low swing) + 0 (above target) + 0 (planted) + 0 (no ground)
        self.assertAlmostEqual(cl.clearance_cost(z, v, ground).item(), 0.08, places=6)
        # relative to the terrain under the foot: 2 cm above a 0.5 m step top costs like 2 cm above floor
        self.assertAlmostEqual(cl.clearance_cost(torch.tensor([[0.52]]), torch.tensor([[[1.0, 0.0]]]),
                                                 torch.tensor([[0.5]])).item(), 0.08, places=6)
        self.assertGreaterEqual(cl.clearance_cost(torch.rand(5, 2), torch.randn(5, 2, 2), torch.rand(5, 2)).min().item(), 0)


if __name__ == '__main__':
    unittest.main()
