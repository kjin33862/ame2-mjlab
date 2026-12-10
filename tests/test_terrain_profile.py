"""Terrain profiles: 'exact' is byte-identical to the muon board; 'lite' keeps every goal on solid ground.

Golden hashes were computed with this file's board_hash on branch muon (f2faed6), before the
profile existed. AME2_FULL_BOARD_TESTS=1 also checks the whole 10x20 lab board (slow, ~3 min).
"""
from copy import deepcopy
import hashlib
import os
import unittest

import mujoco
import numpy as np

from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1
from ame2_mjlab.terrains.allocation import tile_plan
from ame2_mjlab.terrains import native

FULL = os.environ.get('AME2_FULL_BOARD_TESTS') == '1'
FIELDS = ('geom_type', 'geom_size', 'geom_pos', 'geom_quat', 'geom_friction', 'geom_contype', 'geom_conaffinity',
          'geom_condim', 'geom_priority', 'geom_dataid', 'hfield_size', 'hfield_nrow', 'hfield_ncol', 'hfield_data',
          'mesh_vertnum', 'mesh_vert')

# board_hash on muon f2faed6 (lab board: 10 rows x 20 columns, hfield pitch 0.05, stones pitch 0.025)
GOLDEN = {
    ('subset', 'box'): '3787265d74ae5d44930a37927fb50ae6347a450e76498625024eead8ae0b1cc9',
    ('subset', 'hfield'): '9e4798a7a0c5ca27315af05cb5e78d051dfa9cbd6190f9ac1c402fe9c1f56692',
    ('full', 'box'): 'd060c53274933408288fa24c6214ac3d4f8e827e8f7a9a6eff615ee7a16bb1a9',
}


def lab_board():
    cfg = deepcopy(AME2_TERRAINS_CFG_G1)
    cfg.num_cols = 20
    return cfg


def subset(cfg):
    """Rows 0 and 9 of the first column of every family (24 tiles)."""
    first = {}
    for e in tile_plan(cfg):
        first.setdefault(e[2], e[1])
    return [e for e in tile_plan(cfg) if e[1] == first[e[2]] and e[0] in (0, cfg.num_rows-1)]


def compile_tile(geoms):
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name='terrain')
    spec.attach(native.tile_spec(geoms), prefix='t_', frame=body.add_frame())
    return spec.compile()


def tile_digest(cfg, entry, stones, profile=None):
    row, column, family, difficulty, seed = entry
    kw = {} if profile is None else dict(profile=profile)
    tile, geoms = native.native_from_plan(cfg, family, difficulty, seed, row, column, pitch=.05, stones=stones, **kw)
    m = compile_tile(geoms)
    h = hashlib.sha256()
    for name in FIELDS:
        h.update(name.encode()); h.update(np.ascontiguousarray(getattr(m, name)).tobytes())
    for a in (tile.origin, tile.target_patches):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def board_hash(cfg, entries, stones, profile=None):
    h = hashlib.sha256()
    for e in entries:
        h.update(repr(e[:3]).encode()); h.update(tile_digest(cfg, e, stones, profile).encode())
    return h.hexdigest()


def ray_heights(model, xy, z0=10.):
    d = mujoco.MjData(model); mujoco.mj_forward(model, d)
    gid = np.zeros(1, np.int32)
    out = np.empty(len(xy))
    for i, (x, y) in enumerate(xy):
        dist = mujoco.mj_ray(model, d, np.array([x+3e-4, y+4e-4, z0]), np.array([0, 0, -1.]), None, 1, -1, gid)
        out[i] = z0-dist if dist >= 0 else -np.inf
    return out


class ExactProfileIdentityTest(unittest.TestCase):
    """Terrain profile 'exact' (the default) builds the muon board byte for byte."""

    def test_subset_matches_muon(self):
        cfg = lab_board()
        for stones in ('box', 'hfield'):
            self.assertEqual(board_hash(cfg, subset(cfg), stones, 'exact'), GOLDEN[('subset', stones)], stones)
            self.assertEqual(board_hash(cfg, subset(cfg), stones), GOLDEN[('subset', stones)], stones)

    @unittest.skipUnless(FULL, 'AME2_FULL_BOARD_TESTS=1')
    def test_full_lab_board_matches_muon(self):
        cfg = lab_board()
        self.assertEqual(board_hash(cfg, list(tile_plan(cfg)), 'box', 'exact'), GOLDEN[('full', 'box')])

    def test_default_profile_is_exact(self):
        from ame2_mjlab.terrains.entity import SourceTerrainCfg
        from ame2_mjlab.cli import resolve_stones
        self.assertEqual(SourceTerrainCfg().profile, 'exact')
        self.assertEqual(resolve_stones('exact', None, 'hfield'), 'hfield')
        self.assertEqual(resolve_stones('exact', 'box', 'hfield'), 'box')
        self.assertEqual(resolve_stones('lite', None, 'box'), 'hfield')
        with self.assertRaises(SystemExit):
            resolve_stones('lite', 'box', 'box')


class LiteProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = lab_board()
        stones_cols = sorted({e[1] for e in tile_plan(cls.cfg) if e[2] == 'stones'})
        rows = range(cls.cfg.num_rows) if FULL else (0, 4, 9)
        cols = stones_cols if FULL else stones_cols[:1]
        cls.stones = [e for e in tile_plan(cls.cfg) if e[1] in cols and e[0] in rows]

    def test_only_stones_change(self):
        for e in subset(self.cfg):
            same = tile_digest(self.cfg, e, 'hfield', 'lite') == tile_digest(self.cfg, e, 'box', 'exact')
            self.assertEqual(same, e[2] != 'stones', e[:3])

    def test_stones_pit_is_shallow(self):
        for e in self.stones:
            tile, geoms = native.native_from_plan(self.cfg, *e[2:], e[0], e[1], pitch=.05, stones='hfield', profile='lite')
            h, = [g for g in geoms if g.source == 'stones_hfield']
            tops = [np.asarray(c.vertices)[:, 2].max() for m in tile.meshes if native._is_stone_field(m)
                    for c in m.split(only_watertight=False)]
            normal = [t for t in tops if abs(t) < .5]
            self.assertAlmostEqual(h.walking_surface, min(normal), places=9)
            self.assertAlmostEqual(h.pos[2], min(normal)-native.LITE_PIT_DEPTH, places=9)
            self.assertLessEqual(h.walking_surface-h.pos[2], .30+1e-9)
            self.assertEqual(h.data.min(), 0.)                       # the pit bottom exists (gaps)
            self.assertEqual(h.size[3], native.STONES_BASE)

    def test_goal_patches_on_solid_flat_ground(self):
        """Goal patches (identical in both profiles) on the lite stones, checked on a foot-scale disc
        (centre + 8 points at 0.1 m) against the exact board:
        - a centre / disc that is solid on exact is solid on lite: lite puts no goal in a gap or the pit;
        - every disc point more than one hfield pitch from an exact edge, where exact equals the source
          surface, has the exact height (+-1 cm);
        - edges move by up to half a pitch (TERRAIN_LITE.md), so a flat exact disc can touch a ramp on
          lite: at least 99.5 % of the flat exact discs stay flat (measured: 1,754 of 1,754)."""
        ang = np.linspace(0, 2*np.pi, 8, endpoint=False)
        unit = np.stack([np.cos(ang), np.sin(ang)], 1)
        ring = .1*unit
        near = .03*unit                       # > one stones pitch (0.025 m)
        flat_exact = flat_both = interior = 0
        for e in self.stones:
            row, column, family, difficulty, seed = e
            tile, exact = native.native_from_plan(self.cfg, family, difficulty, seed, row, column, pitch=.05, stones='box')
            _, lite = native.native_from_plan(self.cfg, family, difficulty, seed, row, column, pitch=.05,
                                              stones='hfield', profile='lite')
            h, = [g for g in lite if g.source == 'stones_hfield']
            P = tile.target_patches
            disc = np.concatenate([P[:, None, :2], P[:, None, :2]+ring[None]], 1)          # (n, 9, 2)
            me, ml = compile_tile(exact), compile_tile(lite)
            he = ray_heights(me, disc.reshape(-1, 2)).reshape(len(P), 9)
            hl = ray_heights(ml, disc.reshape(-1, 2)).reshape(len(P), 9)
            around = ray_heights(me, (disc[:, :, None]+near[None, None]).reshape(-1, 2)).reshape(len(P), 9, 8)
            # exact's stone boxes have vertical sides; next to a raised stone (a 2.5 m sheared prism) the
            # source surface is its leaning side, which lite samples: compare only where exact = source
            import trimesh
            from ame2_mjlab.terrains.flat_patches import MeshRaycaster
            hs = MeshRaycaster(trimesh.util.concatenate(tile.meshes)).heights(disc.reshape(-1, 2)).reshape(len(P), 9)
            solid = lambda z: z >= h.walking_surface-.1
            for i in range(len(P)):
                if solid(he[i, 0]):
                    self.assertTrue(solid(hl[i, 0]), (e[:3], i))     # no goal over a gap or in the pit
                if solid(he[i]).all():
                    self.assertTrue(solid(hl[i]).all(), (e[:3], i))
                for k in range(9):
                    if solid(he[i, k]) and (np.abs(around[i, k]-he[i, k]) <= .01).all() and abs(hs[i, k]-he[i, k]) <= .01:
                        self.assertLessEqual(abs(hl[i, k]-he[i, k]), .01, (e[:3], i, k))
                        interior += 1
                if solid(he[i]).all() and np.ptp(he[i]) <= .05:
                    flat_exact += 1
                    flat_both += bool(solid(hl[i]).all() and np.ptp(hl[i]) <= .05)
        self.assertGreater(flat_exact, .9*30*len(self.stones))
        self.assertGreater(interior, 8*30*len(self.stones))
        self.assertGreaterEqual(flat_both, .995*flat_exact)

if __name__ == '__main__':
    unittest.main()
