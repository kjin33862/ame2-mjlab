import unittest
import numpy as np
import torch
import trimesh
import warp as wp
wp.config.kernel_cache_dir = '/tmp/ame2-warp'
from ame2_mjlab.terrains.flat_patches import MeshRaycaster, find_flat_patches
from ame2_mjlab.terrains.geometry import FlatPatchSamplingCfg
from ame2_mjlab.terrains.allocation import generate_tile
from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1 as CFG


from source_fixtures import I, source_flat_patches


class FlatPatchTest(unittest.TestCase):
    def test_holes_and_tilted_surface(self):
        mesh = trimesh.creation.box((2., 2., .2))
        ray = MeshRaycaster(mesh)
        h = ray.heights([[0., 0.], [1.5, 0.]])
        self.assertAlmostEqual(h[0], .1, places=4)
        self.assertTrue(np.isinf(h[1]))
        mesh.apply_transform(trimesh.transformations.rotation_matrix(.2, [0, 1, 0]))
        ray = MeshRaycaster(mesh)
        h = ray.heights([[-.5, 0.], [.5, 0.]])
        self.assertAlmostEqual(h[0]-h[1], np.tan(.2), places=4)

    def test_ring_last_hit_and_distribution(self):
        class Slope:
            bounds = np.array([[-6, -6, -2], [6, 6, 2]])
            def heights(self, xy):
                self.xy = xy
                return xy[..., 0]*.2 + xy[..., 1]*.1
        ray = Slope()
        cfg = FlatPatchSamplingCfg(num_patches=5000, patch_radius=.3, max_height_diff=.3,
                                   x_range=(-2, 2), y_range=(-2, 2))
        patches = find_flat_patches(ray, cfg, (0, 0, 0), generator=torch.Generator().manual_seed(42))
        np.testing.assert_allclose(ray.xy[:, 0], ray.xy[:, -1], atol=1e-6)
        np.testing.assert_allclose(patches[:, 2], ray.heights(ray.xy)[:, -1], atol=1e-6)
        self.assertTrue((np.abs(patches[:, :2].mean(0)) < .05).all())
        self.assertTrue(((patches[:, :2] >= -2) & (patches[:, :2] <= 2)).all())

    @unittest.skipUnless(I.exists(), 'Read-only Isaac source unavailable')
    def test_source_rejection_and_sampling(self):
        # Two islands with a real hole; rejected candidates require retries.
        a = trimesh.creation.box((1., 4., .2))
        b = a.copy()
        a.apply_translation((-1., 0., 0.))
        b.apply_translation((1., 0., .3))
        ray = MeshRaycaster(trimesh.util.concatenate([a, b]))
        cfg = FlatPatchSamplingCfg(num_patches=100, patch_radius=.2, max_height_diff=.15,
                                   x_range=(-2, 2), y_range=(-2, 2))
        original = source_flat_patches(ray, cfg, (0., 0., 0.), 73)
        actual = find_flat_patches(ray, cfg, (0., 0., 0.), generator=torch.Generator().manual_seed(73))
        np.testing.assert_array_equal(actual, original)

    def test_targets_across_active_families_and_levels(self):
        for name, sub in CFG.sub_terrains.items():
            for difficulty in ([0., .55, 1.] if sub.proportion else [.5]):
                with self.subTest(family=name, difficulty=difficulty):
                    tile = generate_tile(CFG, name, difficulty, 91)
                    self.assertEqual(tile.target_patches.shape, (sub.flat_patch_sampling['target'].num_patches, 3))
                    self.assertTrue(np.isfinite(tile.target_patches).all())
                    ray = MeshRaycaster(trimesh.util.concatenate(tile.meshes))
                    patch = sub.flat_patch_sampling['target']
                    angles = torch.linspace(0, 2*np.pi, 10).numpy()
                    ring = patch.patch_radius*np.stack([np.cos(angles), np.sin(angles)], -1)
                    h = ray.heights(tile.target_patches[:, None, :2]+ring)
                    self.assertTrue(np.isfinite(h).all())
                    self.assertTrue((np.ptp(h, axis=1) <= patch.max_height_diff+1e-4).all())
                    np.testing.assert_allclose(tile.target_patches[:, 2], h[:, -1], atol=1e-4)
