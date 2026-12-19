import types
import unittest

import numpy as np
import torch
import trimesh
import warp as wp
wp.config.kernel_cache_dir = '/tmp/ame2-warp'
from ame2_mjlab.terrains.flat_patches import MeshRaycaster
from ame2_mjlab.mdp.commands import sample_patch_ids
from ame2_mjlab.eval_goals import install_goal_filter, masked_patch_ids, patch_centre_ok


def stones_tile():
    """Synthetic stones tile: 0.4 m stones (top z=0, 1 mm apart) on a 0.4 m pitch with two stones
    missing: one at (1.2, 0) over a pit floor at z=-1, one at (3.6, 0) where the floor (x < 3) ends,
    so its hole is over void."""
    meshes = []
    for i in range(11):
        for j in range(-5, 6):
            if (i, j) in ((3, 0), (9, 0)):
                continue
            b = trimesh.creation.box((.399, .399, .2)); b.apply_translation((.4*i, .4*j, -.1)); meshes.append(b)
    floor = trimesh.creation.box((3.5, 5., .1)); floor.apply_translation((1.25-.5, 0., -1.05)); meshes.append(floor)
    return MeshRaycaster(trimesh.util.concatenate(meshes))


class CentreTest(unittest.TestCase):
    def setUp(self):
        self.ray = stones_tile()

    def test_hole_void_and_stone(self):
        # centre on a stone; in the missing stone's hole (ring r=0.3 on the stones around it); in
        # the hole over void; just inside a stone next to the hole
        xy = np.array([[2., .4], [1.2, 0.], [3.6, 0.], [1.45, 0.]])
        ok, centre, ring_min = patch_centre_ok(self.ray.heights, xy, .3)
        self.assertEqual(ok.tolist(), [True, False, False, True])
        self.assertAlmostEqual(centre[1], -1., places=3)        # pit floor
        self.assertTrue(np.isinf(centre[2]))                    # no surface
        self.assertAlmostEqual(ring_min[1], 0., places=3)       # the ring itself sits on stones
        # the source's ring test alone accepts the hole patch (all ring points on the flat tops)
        ring = xy[1]+np.stack((.3*np.cos(np.linspace(0, 2*np.pi, 10)), .3*np.sin(np.linspace(0, 2*np.pi, 10))), -1)
        h = self.ray.heights(ring)
        self.assertTrue(np.isfinite(h).all() and np.ptp(h) < .05)

    def test_drop_threshold(self):
        class Step:
            def __call__(self, xy):
                xy = np.asarray(xy); return np.where(np.hypot(xy[..., 0], xy[..., 1]) < .1, self.c, 0.)
        f = Step()
        for c, want in ((-.04, True), (-.06, False), (.2, True)):
            f.c = c
            self.assertEqual(bool(patch_centre_ok(f, np.zeros((1, 2)), .3)[0][0]), want)


class SamplingTest(unittest.TestCase):
    def test_masked_draw_never_returns_rejected_and_matches_source_when_all_valid(self):
        g = torch.Generator().manual_seed(0)
        patches = torch.rand(64, 30, 3, generator=g)*torch.tensor([6., 1., 0.])+torch.tensor([0., -.5, 0.])
        origins = torch.zeros(64, 3)
        torch.manual_seed(5); a = sample_patch_ids(patches, origins, 10.)
        torch.manual_seed(5); b = masked_patch_ids(patches, origins, 10., torch.ones(64, 30, dtype=torch.bool))
        self.assertTrue(torch.equal(a, b))
        valid = torch.ones(64, 30, dtype=torch.bool); valid[:, ::3] = False
        torch.manual_seed(5)
        for _ in range(20):
            ids = masked_patch_ids(patches, origins, 10., valid)
            self.assertTrue(valid[torch.arange(64), ids].all())
        # a tile whose cone patches are all rejected falls back to its other valid patches
        valid = torch.zeros(1, 30, dtype=torch.bool); valid[0, 7] = True
        patches1 = patches[:1].clone(); patches1[0, 7, :2] = torch.tensor([-1., 3.])   # outside the cone
        self.assertEqual(int(masked_patch_ids(patches1, origins[:1], 10., valid)), 7)

    def test_install_on_goal_command(self):
        n = 8
        terrain = types.SimpleNamespace(terrain_levels=torch.zeros(n, dtype=torch.long),
                                        terrain_types=torch.tensor([0, 1]*4), env_origins=torch.zeros(n, 3))
        patches = torch.zeros(1, 2, 30, 3); patches[..., 0] = torch.linspace(1, 5, 30)
        term = types.SimpleNamespace(device='cpu', terrain=terrain, valid_targets=patches, cone_degrees=10.,
                                     target=torch.zeros(n, 3), heading=torch.zeros(n),
                                     robot=types.SimpleNamespace(cfg=types.SimpleNamespace(
                                         init_state=types.SimpleNamespace(pos=(0., 0., .8)))))
        env = types.SimpleNamespace(command_manager=types.SimpleNamespace(get_term=lambda name: term))
        mask = torch.ones(1, 2, 30, dtype=torch.bool); mask[0, 1, :29] = False     # column 1: only patch 29
        install_goal_filter(env, mask)
        for _ in range(10):
            term._resample_command(torch.arange(n))
            self.assertTrue(torch.allclose(term.target[1::2, 0], torch.full((4,), 5.)))
            self.assertTrue(torch.allclose(term.target[:, 2], torch.full((n,), .8)))


if __name__ == '__main__':
    unittest.main()
