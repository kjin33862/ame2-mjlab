"""Native terrain rebuild: exactness checks against the unchanged source meshes."""
from copy import deepcopy
import unittest

import mujoco
import numpy as np
import trimesh

from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1
from ame2_mjlab.terrains.allocation import generate_tile, tile_plan
from ame2_mjlab.terrains.flat_patches import MeshRaycaster
from ame2_mjlab.terrains import native


def plan_entry(cfg, row, column):
    return next(p for p in tile_plan(cfg) if p[0] == row and p[1] == column)


def tile_model(geoms):
    board = mujoco.MjSpec()
    body = board.worldbody.add_body(name='terrain')
    board.attach(native.tile_spec(geoms), prefix='t_', frame=body.add_frame())
    return board.compile()


def cpu_heights(model, xy, z0=60.):
    d = mujoco.MjData(model); mujoco.mj_forward(model, d)
    gid = np.zeros(1, np.int32)
    out = []
    for x, y in xy:
        dist = mujoco.mj_ray(model, d, np.array([x, y, z0]), np.array([0, 0, -1.]), None, 1, -1, gid)
        out.append(z0-dist if dist >= 0 else np.inf)
    return np.array(out)


class NativeTerrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = deepcopy(AME2_TERRAINS_CFG_G1)

    def build(self, row, column, **kw):
        r, c, f, d, s = plan_entry(self.cfg, row, column)
        return native.native_from_plan(self.cfg, f, d, s, r, c, **kw)

    def test_boxes_are_exact(self):
        tile, geoms = self.build(5, 4)                  # stair_down
        self.assertTrue(all(g.kind == 'box' and g.exact for g in geoms))
        for mesh in tile.meshes:
            for comp in mesh.split(only_watertight=False):
                g = native._box_from_vertices(np.asarray(comp.vertices, float))
                corners = np.array([g.pos+g.rot @ (np.array(s)*g.size) for s in np.ndindex(2, 2, 2)
                                    for s in [np.array(s)*2-1]])
                dist = np.linalg.norm(corners[:, None]-np.asarray(comp.vertices)[None], axis=2)
                self.assertLess(dist.min(1).max(), 1e-9)

    def test_stair_up_zero_thickness_platform_becomes_slab_with_exact_top(self):
        tile, geoms = self.build(3, 6)                  # stair_up
        slabs = [g for g in geoms if g.source == 'slab']
        self.assertEqual(len(slabs), 1)
        top = slabs[0].pos[2]+slabs[0].size[2]
        flat = [m for m in tile.meshes if np.ptp(np.asarray(m.vertices)[:, 2]) < 1e-9]
        self.assertTrue(any(abs(m.vertices[0, 2]-top) < 1e-9 for m in flat))

    def test_previously_unbuildable_climb_tiles_convert(self):
        for row, column in [(8, 20), (9, 22), (8, 23)]:
            _, geoms = self.build(row, column)
            self.assertEqual(sum(g.source == 'capped' and g.kind == 'hfield' for g in geoms),
                             sum(g.source == 'capped' and g.kind == 'box' for g in geoms))

    def test_cap_base_reaches_box_bottom(self):
        """Thick solids (tunnelling fix): a cap hfield's base spans its whole box below the cap."""
        _, geoms = self.build(8, 20)
        caps = [g for g in geoms if g.source == 'capped' and g.kind == 'hfield']
        boxes = [g for g in geoms if g.source == 'capped' and g.kind == 'box']
        self.assertTrue(caps)
        for cap, box in zip(caps, boxes):
            np.testing.assert_allclose(cap.rot, box.rot)
            bottom = box.pos-box.rot[:, 2]*box.size[2]
            self.assertAlmostEqual(float(cap.size[3]), float((cap.pos-bottom) @ box.rot[:, 2]), places=9)

    def test_heightfield_matches_source_where_no_vertices_shift(self):
        r, c, f, d, s = min((p for p in tile_plan(self.cfg) if p[2] == 'rough'), key=lambda p: p[3])
        tile, geoms = native.native_from_plan(self.cfg, f, d, s, r, c)
        self.assertEqual(geoms[0].shifted_vertices, 0)
        m = tile_model(geoms)
        lo, hi = tile.meshes[0].bounds[0], tile.meshes[0].bounds[1]
        xy = np.random.default_rng(0).uniform(lo[:2]+.05, hi[:2]-.05, (400, 2))
        np.testing.assert_allclose(cpu_heights(m, xy), MeshRaycaster(tile.meshes[0]).heights(xy), atol=2e-4)

    def test_resampled_heightfield_reduces_error(self):
        r, c, f, d, s = max((p for p in tile_plan(self.cfg) if p[2] == 'rough'), key=lambda p: p[3])
        xy = None
        errors = []
        for pitch in (.1, .025):
            tile, geoms = native.native_from_plan(self.cfg, f, d, s, r, c, pitch=pitch)
            lo, hi = tile.meshes[0].bounds[0], tile.meshes[0].bounds[1]
            if xy is None:
                xy = np.random.default_rng(1).uniform(lo[:2]+.35, hi[:2]-.35, (1500, 2))
            errors.append(np.abs(cpu_heights(tile_model(geoms), xy)-MeshRaycaster(tile.meshes[0]).heights(xy)).mean())
        self.assertLess(errors[1], .5*errors[0])

    def test_stones_are_exact_convex_meshes(self):
        tile, geoms = self.build(4, 50)                 # stones
        stones = [g for g in geoms if g.source == 'stone_mesh']
        self.assertGreater(len(stones), 100)
        source = {tuple(np.round(np.sort(np.asarray(c.vertices), axis=0).ravel(), 9))
                  for m in tile.meshes for c in m.split(only_watertight=False) if len(c.vertices) == 8}
        for g in stones[:50]:
            self.assertIn(tuple(np.round(np.sort(g.data+g.pos, axis=0).ravel(), 9)), source)

    def test_tile_hfield_overlaps_seam(self):
        _, geoms = self.build(0, 0)                     # rough
        m = tile_model(geoms)
        self.assertAlmostEqual(m.hfield_size[0][0], geoms[0].size[0]+native.SEAM)
        _, boxes = self.build(5, 4)
        mb = tile_model(boxes)
        self.assertTrue(np.allclose(mb.geom_size, np.array([g.size for g in boxes])+native.SEAM/2))
        self.assertEqual(m.nflex, 0)


if __name__ == '__main__':
    unittest.main()


class HfieldContactCapTest(unittest.TestCase):
    def test_cap_override_reaches_the_kernel_module(self):
        from mujoco_warp._src import collision_convex as cc
        from ame2_mjlab.hfield_contacts import apply_hfield_contact_cap, HFIELD_MAX_CONTACTS
        from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
        self.assertEqual(make_env_cfg('lab').ame2_hfield_max_contacts, HFIELD_MAX_CONTACTS)
        apply_hfield_contact_cap(HFIELD_MAX_CONTACTS)      # idempotent once applied by an env
        self.assertEqual(cc.MJ_MAXCONPAIR, HFIELD_MAX_CONTACTS)
        self.assertEqual(cc.vec_maxconpair._length_, HFIELD_MAX_CONTACTS)
        self.assertEqual(cc.mat_maxconpair._shape_, (HFIELD_MAX_CONTACTS, 3))
