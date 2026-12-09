"""Diagnostics are logging only: surface map lookups, tunnelling flags, per-family counts."""
import os
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

from ame2_mjlab.diagnostics import (SurfaceMap, TerrainSolids, TrainingDiagnostics, TunnelStopRule, TUNNEL_TOL,
                                   SPIKE_STEP_REWARD, exact_depths)
from ame2_mjlab.mdp.rewards import REWARD_NAMES


def fake_terrain():
    # 2 x 4 m board at pitch .5 -> map (4, 8). Hfield ground at 0 (solid below), a 1 m pit at
    # cell (1, 5), a floating 0.2 m slat (box) at cell (2, 1) with top .5, and a void at (3, 0).
    surface = np.zeros((4, 8), np.float32)
    under = np.full((4, 8), -np.inf, np.float32)
    surface[1, 5] = -1.
    surface[2, 1], under[2, 1] = .5, .3
    surface[3, 0] = under[3, 0] = np.nan
    return NS(surface_map=surface, underside_map=under, surface_pitch=.5, surface_origin=(-1., -2.),
              column_names=('rough', 'stones'), terrain_types=torch.tensor([0, 1, 1]))


def at(x, y, z):
    return torch.tensor([[x, y, z]])


class SurfaceMapTest(unittest.TestCase):
    def setUp(self):
        self.m = SurfaceMap(fake_terrain(), 'cpu')

    def depth(self, x, y, z):
        return self.m.depth_in_solid(at(x, y, z))[0].item()

    def test_below_hfield_is_in_solid(self):
        self.assertAlmostEqual(self.depth(-.75, -1.25, -.2), .2, places=3)
        self.assertLess(self.depth(-.75, -1.25, -TUNNEL_TOL+.01), TUNNEL_TOL)
        self.assertGreater(self.depth(-.75, -1.25, -5.), 1.)             # passed through: still flagged

    def test_pit_and_its_neighbours_use_the_pit_bottom(self):
        self.assertLess(self.depth(-.25, .75, -.9), 0.)                  # in the pit
        self.assertLess(self.depth(.25, 1.25, -.5), 0.)                  # next to the pit (pooled minimum)

    def test_box_only_its_own_volume(self):
        self.assertTrue(np.isinf(self.depth(.25, -1.25, .1)))            # under the slat: open space
        self.assertFalse(self.depth(.25, -1.25, .35) > TUNNEL_TOL)       # inside the slat but next to a void: not flagged

    def test_void_and_off_board_never_flag(self):
        self.assertTrue(np.isinf(self.depth(.75, -1.75, -3.)))           # void cell
        self.assertTrue(np.isinf(self.depth(.75, -1.25, -3.)))           # next to the void
        self.assertTrue(np.isinf(self.depth(5., 5., -3.)))               # off the board


class FamilyCountTest(unittest.TestCase):
    def test_spike_and_tunnel_episodes_by_family(self):
        os.environ['AME2_COUNT_OVERFLOW'] = '0'
        terrain = fake_terrain()
        env = NS(unwrapped=NS(scene=NS(terrain=terrain), device='cpu', num_envs=3))
        d = TrainingDiagnostics(env, 384, list(REWARD_NAMES))
        comp = torch.zeros(3, 23)
        comp[1, REWARD_NAMES.index('joint_pos_limits')] = SPIKE_STEP_REWARD-1      # spike in env 1 (stones)
        comp[2, REWARD_NAMES.index('early_termination_penalty')] = -10.            # termination is not a spike
        probe = dict(tunnel=torch.tensor([True, False, False]), tunnel_depth=torch.tensor([.2, 0., 0.]),
                     cap_load=torch.tensor([10., 400., 0.]))
        d.step(dict(reward_components=comp, ame2_probe=probe), torch.tensor([False, True, True]))
        probe = dict(tunnel=torch.zeros(3, dtype=torch.bool), tunnel_depth=torch.zeros(3), cap_load=torch.zeros(3))
        d.step(dict(reward_components=torch.zeros(3, 23), ame2_probe=probe), torch.tensor([True, False, False]))
        out = d.finish_iteration()
        self.assertEqual(out['Diag/rough/episodes'], 1)
        self.assertEqual(out['Diag/rough/tunnel_episodes'], 1)
        self.assertEqual(out['Diag/rough/tunnel_steps'], 1)
        self.assertEqual(out['Diag/rough/spike_episodes'], 0)
        self.assertEqual(out['Diag/stones/episodes'], 2)
        self.assertEqual(out['Diag/stones/spike_episodes'], 1)
        self.assertEqual(out['Diag/stones/spike_tunnel'], 0)
        self.assertEqual(out['Diag/stones/cap_risk_steps'], 1)
        self.assertEqual(out['Diag/all/overflow_lines'], 0)
        self.assertEqual(d.totals['tunnel_steps'], 1)
        self.assertEqual(d.finish_iteration()['Diag/all/episodes'], 0)



class TunnelEventTest(unittest.TestCase):
    def probe(self, tunnel, depth, events=()):
        return dict(tunnel=torch.tensor(tunnel), tunnel_depth=torch.tensor(depth), cap_load=torch.zeros(3),
                    events=[dict(env=e, family='stones', column=1, level=0, body='left_ankle_roll_link',
                                 depth=d, pos=[0., 0., 0.], speed=1., vz=-1., geom='g', map_depth=d)
                            for e, d in events])

    def test_one_event_per_contiguous_tunnelling_run(self):
        os.environ['AME2_COUNT_OVERFLOW'] = '0'
        env = NS(unwrapped=NS(scene=NS(terrain=fake_terrain()), device='cpu', num_envs=3))
        d = TrainingDiagnostics(env, 384, list(REWARD_NAMES))
        comp = torch.zeros(3, 23)
        no = torch.zeros(3, dtype=torch.bool)
        d.step(dict(reward_components=comp, ame2_probe=self.probe([False, True, False], [0., .06, 0.], [(1, .06)])), no)
        d.step(dict(reward_components=comp, ame2_probe=self.probe([False, True, False], [0., .09, 0.], [(1, .09)])), no)
        d.step(dict(reward_components=comp, ame2_probe=self.probe([False, False, False], [0., 0., 0.])), no)
        d.step(dict(reward_components=comp, ame2_probe=self.probe([False, True, False], [0., .07, 0.], [(1, .07)])),
               torch.tensor([False, True, False]))
        # same env tunnels again in its next episode: a new event
        d.step(dict(reward_components=comp, ame2_probe=self.probe([False, True, False], [0., .08, 0.], [(1, .08)])), no)
        out = d.finish_iteration()
        self.assertEqual(out['Diag/all/tunnel_events'], 3)
        self.assertEqual([e['depth'] for e in d.last_events], [.09, .07, .08])
        self.assertEqual([e['step'] for e in d.last_events], [0, 3, 4])
        self.assertAlmostEqual(d.last_max_tunnel_depth, .09, places=6)
        self.assertEqual(out['Diag/all/tunnel_steps'], 4)

    def test_stop_rule(self):
        r = TunnelStopRule()
        self.assertIsNone(r.update(1, 1, .06))
        self.assertIsNone(r.update(50, 2, .1))
        self.assertIsNotNone(r.update(100, 1, .07))          # 4 events in iterations 1..100
        r = TunnelStopRule()
        self.assertIsNone(r.update(1, 3, .06))
        self.assertIsNone(r.update(101, 3, .06))             # iteration 1 left the window
        self.assertIsNone(r.update(150, 0, 0.))
        self.assertIsNotNone(r.update(200, 1, .06))          # 3 (it. 101) + 1 within 101..200
        self.assertIsNotNone(TunnelStopRule().update(7, 1, .21))   # one deep event
        self.assertIsNone(TunnelStopRule().update(7, 1, .2))


SOLIDS_XML = """
<mujoco>
  <asset><hfield name="slope" nrow="3" ncol="5" size="1 .5 .4 .3"
          elevation="0 .25 .5 .75 1  0 .25 .5 .75 1  0 .25 .5 .75 1"/></asset>
  <worldbody>
    <geom name="stone_a" type="box" pos="0 0 -.5" size=".25 .25 .5"/>
    <geom name="stone_b" type="box" pos=".8 0 -.5" size=".25 .25 .5"/>
    <geom name="platform" type="box" pos="3 0 -.5" size=".7 .7 .5"/>
    <geom name="turned" type="box" pos="0 3 0" size="1 .1 .2" euler="0 0 45"/>
    <geom name="ramp" type="hfield" hfield="slope" pos="5 3 0"/>
    <body name="robot" pos="0 0 5"><freejoint/><geom type="sphere" size=".1"/></body>
  </worldbody>
</mujoco>"""


class TerrainSolidsTest(unittest.TestCase):
    """Exact second stage of the tunnelling test: only points inside a terrain solid count."""

    @classmethod
    def setUpClass(cls):
        import mujoco
        cls.m = mujoco.MjModel.from_xml_string(SOLIDS_XML)
        cls.d = mujoco.MjData(cls.m)
        mujoco.mj_kinematics(cls.m, cls.d)
        cls.solids = TerrainSolids(cls.m, cls.d)

    def name(self, g):
        return self.m.geom(g).name

    def test_open_gap_between_stones_does_not_count(self):
        for p in ((.4, 0, -.3), (.4, 0, -1.4), (.4, .1, -.05)):       # in the gap, at any depth
            self.assertEqual(self.solids.depth(p), (-np.inf, -1), p)

    def test_inside_a_stone_counts_with_nearest_face_depth(self):
        depth, g = self.solids.depth((.05, 0, -.3))                   # 0.2 m from the side faces, 0.3 from the top
        self.assertEqual(self.name(g), 'stone_a')
        self.assertAlmostEqual(depth, .2, places=6)
        depth, g = self.solids.depth((.8, .2, -.6))                   # 0.05 m from stone_b's +y face
        self.assertEqual(self.name(g), 'stone_b')
        self.assertAlmostEqual(depth, .05, places=6)

    def test_open_space_under_a_floating_platform_does_not_count(self):
        # the 4703 case: under the stones tile's start platform (box bottom at -1) is open void
        self.assertEqual(self.solids.depth((3.6, -.4, -1.33)), (-np.inf, -1))
        self.assertGreater(self.solids.depth((3.6, -.4, -.9))[0], 0)

    def test_rotated_box(self):
        c, s_ = np.cos(np.pi/4), np.sin(np.pi/4)
        along, across = np.array([c, s_, 0]), np.array([-s_, c, 0])
        self.assertEqual(self.name(self.solids.depth(np.array([0, 3, 0])+.9*along)[1]), 'turned')
        self.assertEqual(self.solids.depth(np.array([0, 3, 0])+.15*across)[1], -1)
        self.assertEqual(self.solids.depth(np.array([0, 3, 0])+.9*np.array([1, 0, 0]))[1], -1)   # inside its AABB only

    def test_hfield_between_surface_and_base(self):
        import mujoco
        top = lambda x, y: .4*TerrainSolids.hfield_height(self.solids.hf_data[0], 1, .5, x-5, y-3)
        # interpolated surface matches MuJoCo's own ray casts on the sloped field
        for x, y in ((4.3, 2.8), (5., 3.), (5.6, 3.3), (5.95, 2.6)):
            g = np.array([-1], np.int32)
            dist = mujoco.mj_ray(self.m, self.d, np.array([x, y, 2.]), np.array([0, 0, -1.]), None, 1,
                                 self.m.body('robot').id, g)
            self.assertAlmostEqual(2.-dist, top(x, y), places=4)
        self.assertEqual(self.name(self.solids.depth((5.5, 3, top(5.5, 3)-.1))[1]), 'ramp')     # below the surface
        self.assertEqual(self.solids.depth((5.5, 3, top(5.5, 3)+.01))[1], -1)                  # above it
        self.assertEqual(self.solids.depth((5.5, 3, -.35))[1], -1)                             # below the base (-.3)
        self.assertEqual(self.solids.depth((6.1, 3, .1))[1], -1)                               # outside its xy extent

    def test_exact_stage_overrides_the_map(self):
        # the surface map flags all three points (map depth > 0); only the one inside a solid survives
        pos = torch.tensor([[[.4, 0, -.3], [.05, 0, -.3]], [[3.6, -.4, -1.33], [9., 9., 9.]]])
        map_depth = torch.tensor([[.3, .3], [1.37, -float('inf')]])
        depth, geoms = exact_depths(map_depth, pos, self.solids)
        self.assertEqual(depth[0, 0].item(), -float('inf'))
        self.assertAlmostEqual(depth[0, 1].item(), .2, places=5)
        self.assertEqual(depth[1, 0].item(), -float('inf'))
        self.assertEqual(list(geoms), [(0, 1)])
        self.assertEqual(((depth > TUNNEL_TOL).any(-1)).tolist(), [True, False])


if __name__ == '__main__':
    unittest.main()
