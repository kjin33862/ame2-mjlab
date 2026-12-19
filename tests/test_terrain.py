import copy
from collections import Counter
import unittest
import numpy as np
from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1 as CFG
from ame2_mjlab.terrains.allocation import column_families, generate_tile, numpy_seed, environment_columns, tile_plan
from source_fixtures import A, I, source_terrains


class TerrainTest(unittest.TestCase):
    def test_allocation(self):
        families = column_families(CFG)
        count = Counter(families)
        self.assertEqual(len(families), 60)
        self.assertEqual(len(count), 12)
        self.assertEqual(count['climb_up'], 12)
        self.assertEqual(count['stones'], 18)
        self.assertTrue(all(v == 3 for k, v in count.items() if k not in ('stones', 'climb_up')))
        self.assertEqual(len(CFG.sub_terrains), 16)
        counts = np.bincount(environment_columns(4096).numpy())
        self.assertEqual(len(counts), 60)
        self.assertEqual(counts.max()-counts.min(), 1)

    def test_difficulty_plan(self):
        plan = list(tile_plan(CFG))
        self.assertEqual(len(plan), 600)
        self.assertEqual(plan, list(tile_plan(CFG)))
        self.assertEqual(len({(r, c) for r, c, *_ in plan}), 600)
        residual = []
        for row, col, family, d, seed in plan:
            self.assertGreaterEqual(d, row/10)
            self.assertLess(d, (row+1)/10)
            self.assertEqual(family, column_families(CFG)[col])
            residual.append(d*10-row)
        self.assertLess(abs(np.mean(residual)-.5), .05)

    @unittest.skipUnless(A.exists() and I.exists(), 'Read-only source references unavailable')
    def test_source_geometry_and_origins(self):
        source = source_terrains()
        for name, cfg in CFG.sub_terrains.items():
            for difficulty in ([0., .55, 1.] if cfg.proportion else [.5]):
                with self.subTest(family=name, difficulty=difficulty):
                    with numpy_seed(313):
                        expected, origin = source.sub_terrains[name].function(difficulty, copy.deepcopy(source.sub_terrains[name]))
                    tile = generate_tile(CFG, name, difficulty, 313, row=3, column=17, sample_patches=False)
                    offset = np.array([3*12-60, 17*12-360, 0])
                    np.testing.assert_allclose(tile.origin, origin+offset, atol=1e-12)
                    self.assertEqual(len(tile.meshes), len(expected))
                    for actual, original in zip(tile.meshes, expected):
                        np.testing.assert_array_equal(actual.faces, original.faces)
                        np.testing.assert_allclose(actual.vertices, original.vertices+offset, atol=1e-12)

    def test_rng_does_not_leak(self):
        np.random.seed(101)
        before = np.random.get_state()
        generate_tile(CFG, 'gap', .8, 123, sample_patches=False)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
