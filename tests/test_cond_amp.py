"""Terrain-conditioned AMP (learning/cond_amp.py): rules, data, critic widening, and the guarantee that
with style weight 0 the rewards and observations equal the exact AME-2 baseline."""
import contextlib
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import warp as wp
wp.config.kernel_cache_dir = '/tmp/ame2-warp'

from ame2_mjlab.learning import cond_amp as ca
from ame2_mjlab.learning.models import build_models
from ame2_mjlab.mdp.rewards import REWARD_NAMES
from ame2_mjlab.tasks.g1.robot import nominal_layout


def write_synthetic_dataset(root):
    """One 2 s clip per motion group (constant pelvis velocity) plus one gap-labelled clip."""
    names = nominal_layout().body_names
    rng = np.random.default_rng(0)
    vel = dict(standing=(0, 0, 0), sideways=(0, .3, 0), backward=(-.3, 0, 0), slow_forward=(.3, 0, 0),
               walk=(.7, 0, 0), jog=(1.2, 0, 0), arc=(.4, 0, .6), gap=(.4, 0, 0))
    index = []
    (root/'clips').mkdir()
    for g, (vx, vy, wz) in vel.items():
        t = 100
        pos = rng.normal(size=(t, len(names), 3)).astype(np.float32)
        quat = rng.normal(size=(t, len(names), 4)).astype(np.float32)
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        quat[:, 0] = (1, 0, 0, 0)                    # pelvis upright, yaw 0: heading frame = world
        lin = rng.normal(scale=.1, size=(t, len(names), 3)).astype(np.float32)
        ang = rng.normal(scale=.1, size=(t, len(names), 3)).astype(np.float32)
        lin[:, 0] = (vx, vy, 0); ang[:, 0] = (0, 0, wz)
        labels = np.full(t-1, ca.GROUP_INDEX[g] if g == 'gap' else ca.GROUP_INDEX['walk'], np.int8)
        f = f'clips/{g}.npz'
        np.savez(root/f, fps=np.array([50.]), labels=labels, group_names=np.array(ca.GROUPS),
                 body_pos_w=pos, body_quat_w=quat, body_lin_vel_w=lin, body_ang_vel_w=ang)
        index.append(dict(clip=g, file=f))
    (root/'index.json').write_text(json.dumps(index))


class RulesTest(unittest.TestCase):
    def test_condamp_h_thresholds(self):
        v = torch.tensor([[0., 0, 2], [0, .3, 0], [-.3, 0, 0], [.3, 0, 0], [.7, 0, 0], [1.2, 0, 0], [.4, 0, .6],
                          [.05, .12, 0]])
        g, nearest = ca.command_group(*v.T)
        self.assertEqual([ca.GROUPS[i] for i in g],
                         ['standing', 'sideways', 'backward', 'slow_forward', 'walk', 'jog', 'arc', 'standing'])
        self.assertEqual(nearest.tolist(), [False]*7+[True])

    def test_trailing_mean_matches_rollout_average(self):
        v = torch.randn(40, 3, dtype=torch.float64)
        avg = ca.VelocityAverage(1, 25, 'cpu')
        online = torch.stack([avg.push(v[i:i+1].float())[0] for i in range(40)])
        torch.testing.assert_close(online.double(), ca.trailing_mean(v, 25), atol=1e-5, rtol=1e-5)

    def test_route_masks_terrain_columns(self):
        families = ['rough', 'stair_up', 'stair_down', 'stones', 'gap', 'climb_up']
        col = torch.tensor([ca.GROUP_INDEX[ca.FAMILY_TERRAIN_GROUP[f]] if f in ca.FAMILY_TERRAIN_GROUP else -1
                            for f in families])
        vel = torch.tensor([[.7, 0, 0]]*6)
        mask, _, _ = ca.route_masks(vel, torch.arange(6), col, torch.ones(ca.NUM_GROUPS, dtype=torch.bool))
        walk = ca.GROUP_INDEX['walk']
        self.assertTrue((mask[:, walk] == 1).all())
        self.assertEqual(mask.sum(1).tolist(), [1, 2, 2, 2, 2, 1])
        self.assertEqual(mask[3, ca.GROUP_INDEX['gap']].item(), 1.)
        self.assertEqual(mask[4, ca.GROUP_INDEX['gap']].item(), 1.)


    def test_standing_only_near_goal(self):
        """Policy side: still within 0.5 m of the goal -> standing; still at >= 0.5 m -> slow_forward.
        Moving samples are unaffected; without a goal distance (expert labelling) standing stays."""
        vel = torch.tensor([[0., 0, 0], [0., 0, 0], [0.02, 0, 1.], [.7, 0, 0]])
        d = torch.tensor([.49, .5, 2., 3.])
        avail = torch.ones(ca.NUM_GROUPS, dtype=torch.bool)
        _, g, _ = ca.route_masks(vel, torch.zeros(4, dtype=torch.long), torch.tensor([-1]), avail, d)
        self.assertEqual([ca.GROUPS[i] for i in g], ['standing', 'slow_forward', 'slow_forward', 'walk'])
        _, g, _ = ca.route_masks(vel, torch.zeros(4, dtype=torch.long), torch.tensor([-1]), avail)
        self.assertEqual([ca.GROUPS[i] for i in g], ['standing', 'standing', 'standing', 'walk'])


class ProgressGateTest(unittest.TestCase):
    """Task-conditioned style (style_gate='progress'): 50 steps = 1.0 s window, 0.02 m, 0.5 m."""

    def run_gate(self, d, restart_at=()):
        gate = ca.ProgressGate(1, 50, 'cpu')
        out = []
        for t, v in enumerate(d):
            out.append(bool(gate.update(torch.tensor([float(v)]), torch.tensor([t in restart_at]))[0]))
        return out

    def test_steady_approach_paid(self):
        d = 5.0-0.01*torch.arange(300)                      # 0.5 m/s toward the goal
        paid = self.run_gate(d)
        self.assertFalse(paid[0])                           # no progress yet at the first step
        self.assertTrue(all(paid[2:]))                      # 0.02 m after two steps, then always

    def test_back_and_forth_without_new_minimum_not_paid(self):
        approach = [4.0-0.01*t for t in range(50)]          # reaches 3.51
        osc = [3.8+0.25*math.sin(2*math.pi*t/40) for t in range(300)]   # never below 3.55: no new minimum
        paid = self.run_gate(approach+osc)
        self.assertTrue(all(paid[2:50]))
        self.assertFalse(any(paid[50+50:]))                 # once the last new minimum is over 1 s old
        self.assertTrue(paid[50])                           # still inside the 1 s window right after

    def test_standing_far_not_paid(self):
        self.assertFalse(any(self.run_gate([3.0]*200)))

    def test_standing_near_goal_paid(self):
        self.assertTrue(all(self.run_gate([0.3]*200)))
        self.assertFalse(any(self.run_gate([0.5]*200)))     # 0.5 m itself is outside (d < 0.5)

    def test_reset_on_new_episode(self):
        # episode 1 gets to 1.0 m; episode 2 starts at 4.0 m: its minimum restarts at 4.0 (not 1.0),
        # standing there is not paid, approaching again is paid at once
        ep1 = [3.0-0.02*t for t in range(100)]              # down to 1.02
        ep2_stand = [4.0]*80
        ep2_go = [4.0-0.01*t for t in range(1, 60)]
        paid = self.run_gate(ep1+ep2_stand+ep2_go, restart_at=(100,))
        self.assertFalse(any(paid[100:180]))
        self.assertTrue(all(paid[182:]))
        # without the restart the old minimum (1.02) leaves episode 2 unpaid once episode 1's last
        # progress is more than 1 s old
        self.assertFalse(any(self.run_gate(ep1+ep2_stand+ep2_go)[150:]))

    def test_batched_envs_independent(self):
        gate = ca.ProgressGate(3, 50, 'cpu')
        for t in range(120):
            d = torch.tensor([5.0-0.01*t, 3.0, 0.2])
            paid = gate.update(d, torch.zeros(3, dtype=torch.bool))
        self.assertEqual(paid.tolist(), [True, False, True])


class LocalTerrainTest(unittest.TestCase):
    """local_terrain_group on synthetic height maps of the critic grid (x -0.5..1.5, y -0.56..0.56)."""

    def setUp(self):
        from ame2_mjlab.sensors.height_scan import grid_coordinates
        self.grid = grid_coordinates()
        self.gx = self.grid[..., 0]

    def classify(self, height_fn, ref=0.0):
        z = height_fn(self.gx.clone())[None]
        x, profile = ca.scan_profile(z, self.grid)
        g = ca.local_terrain_group(x, profile, torch.tensor([ref]))[0].item()
        return 'none' if g < 0 else ca.GROUPS[g]

    def test_flat_is_motion_group_only(self):
        self.assertEqual(self.classify(lambda x: torch.zeros_like(x)), 'none')
        self.assertEqual(self.classify(lambda x: 0.03*(x > 0.3).float()), 'none')       # below 4 cm

    def test_step_up(self):
        self.assertEqual(self.classify(lambda x: 0.066*(x > 0.35).float()), 'stairs_up')   # stair_up L0 riser
        self.assertEqual(self.classify(lambda x: 0.165*torch.floor((x+0.1)/0.3).clamp(min=0)), 'stairs_up')
        self.assertEqual(self.classify(lambda x: 0.10*(x > 0.9).float()), 'none')          # beyond 0.6 m

    def test_step_down(self):
        self.assertEqual(self.classify(lambda x: -0.066*(x > 0.35).float()), 'stairs_down')
        # a deep drop whose far side is out of sight (wider than the gap rule) is a step down
        self.assertEqual(self.classify(lambda x: -0.8*(x > 0.3).float()), 'stairs_down')

    def test_gap(self):
        def gap(lo, hi, depth=-0.8):
            return lambda x: torch.where((x > lo) & (x < hi), torch.full_like(x, depth), torch.zeros_like(x))
        self.assertEqual(self.classify(gap(0.30, 0.46)), 'gap')                 # 16 cm stones gap
        self.assertEqual(self.classify(gap(0.30, 0.82)), 'gap')                 # 0.52 m
        self.assertEqual(self.classify(gap(0.30, 1.05)), 'stairs_down')         # 0.75 m: too wide
        self.assertEqual(self.classify(gap(0.30, 0.46, depth=-0.10)), 'stairs_down')   # 10 cm: not a drop
        self.assertEqual(self.classify(gap(0.30, 0.46, depth=float('nan'))), 'gap')    # void (no hit)
        self.assertEqual(self.classify(gap(0.70, 0.86)), 'none')                # starts beyond 0.6 m

    def test_first_change_decides_and_side_band(self):
        # down first, then up within the window: the first change (down) decides
        f = lambda x: torch.where(x > 0.45, torch.full_like(x, 0.1), torch.where(x > 0.2, torch.full_like(x, -0.06), torch.zeros_like(x)))
        self.assertEqual(self.classify(f), 'stairs_down')
        # a riser only outside the centre band (|y| > 0.12) is ignored
        z = 0.1*((self.gx > 0.3) & (self.grid[..., 1].abs() > 0.2)).float()
        x, profile = ca.scan_profile(z[None], self.grid)
        self.assertEqual(ca.local_terrain_group(x, profile, torch.zeros(1)).tolist(), [-1])

    def test_reference_is_feet_ground(self):
        # standing on a 0.5 m step top, flat ahead: no terrain group; same map seen from the floor: up
        f = lambda x: torch.full_like(x, 0.5)
        self.assertEqual(self.classify(f, ref=0.5), 'none')
        self.assertEqual(self.classify(f, ref=0.0), 'stairs_up')

    def test_route_masks_local_override(self):
        vel = torch.tensor([[.7, 0, 0]]*3)
        col = torch.tensor([ca.GROUP_INDEX['stairs_up']])
        avail = torch.ones(ca.NUM_GROUPS, dtype=torch.bool)
        local = torch.tensor([-1, ca.GROUP_INDEX['gap'], ca.GROUP_INDEX['stairs_down']])
        mask, _, _ = ca.route_masks(vel, torch.zeros(3, dtype=torch.long), col, avail, None, local)
        self.assertEqual(mask.sum(1).tolist(), [1, 2, 2])
        self.assertEqual(mask[:, ca.GROUP_INDEX['stairs_up']].tolist(), [0, 0, 0])
        self.assertEqual(mask[1, ca.GROUP_INDEX['gap']].item(), 1.)
        avail[ca.GROUP_INDEX['gap']] = False                 # a group without expert data adds nothing
        mask, _, _ = ca.route_masks(vel, torch.zeros(3, dtype=torch.long), col, avail, None, local)
        self.assertEqual(mask.sum(1).tolist(), [1, 1, 2])

    def test_scan_grid_order(self):
        """The critic rays are the grid flattened x-major ('ij'), so hit z reshapes to [26, 15]."""
        from ame2_mjlab.sensors.height_scan import SourceGridPattern
        offsets, _ = SourceGridPattern().generate_rays(None, 'cpu')
        torch.testing.assert_close(offsets[:, :2].reshape(26, 15, 2), self.grid)


class CriticTest(unittest.TestCase):
    def test_widened_critic_keeps_rng_and_23_heads(self):
        dim = nominal_layout().critic_dim
        torch.manual_seed(5); a_actor, a_critic = build_models(dim); rng_a = torch.get_rng_state()
        torch.manual_seed(5); b_actor, b_critic = build_models(dim, extra_value_heads=1); rng_b = torch.get_rng_state()
        torch.testing.assert_close(rng_a, rng_b, atol=0, rtol=0)
        for k, v in a_actor.state_dict().items():
            torch.testing.assert_close(b_actor.state_dict()[k], v, atol=0, rtol=0)
        from tensordict import TensorDict
        obs = TensorDict({'critic': torch.randn(7, dim)}, batch_size=[7])
        va, vb = a_critic(obs), b_critic(obs)
        self.assertEqual(tuple(vb.shape), (7, 24))
        torch.testing.assert_close(vb[:, :23], va, atol=0, rtol=0)


class SyntheticDataTest(unittest.TestCase):
    def test_relabel_and_sample(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            write_synthetic_dataset(Path(d))
            data = ca.GroupedMotionData(d, nominal_layout().body_names, window=25)
        # every motion clip is relabelled from its velocity; the gap clip keeps its stored label
        for g in ca.COMMAND_GROUPS+('gap',):
            self.assertEqual(int(data.group_counts[ca.GROUP_INDEX[g]]), 99, g)
        self.assertEqual(int(data.group_counts[ca.GROUP_INDEX['stairs_up']]), 0)
        mask = torch.zeros(64, ca.NUM_GROUPS); mask[:, ca.GROUP_INDEX['jog']] = 1; mask[:32, ca.GROUP_INDEX['gap']] = 1
        rng = torch.get_rng_state()
        data.generator = torch.Generator().manual_seed(0)
        s, s1, g = data.sample(mask)
        torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)   # own generator only
        self.assertTrue(set(g[32:].tolist()) == {ca.GROUP_INDEX['jog']})
        self.assertTrue(set(g[:32].tolist()) <= {ca.GROUP_INDEX['jog'], ca.GROUP_INDEX['gap']})
        self.assertEqual(tuple(s.shape), (64, 195))

    def test_exclude_clips_with_mirrors(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            write_synthetic_dataset(Path(d))
            index = json.loads((Path(d)/'index.json').read_text())
            index.append(dict(index[-1], clip='gap_M'))                     # a mirror of the gap clip
            (Path(d)/'index.json').write_text(json.dumps(index))
            data = ca.GroupedMotionData(d, nominal_layout().body_names, window=25, exclude=('gap',))
        self.assertEqual(data.excluded, ['gap', 'gap_M'])
        self.assertNotIn('gap', data.clips)
        self.assertEqual(int(data.group_counts[ca.GROUP_INDEX['gap']]), 0)


@unittest.skipUnless((Path.home()/'ref/amp_groups_kit32/index.json').exists(), 'local motion data not present')
class LocalDataTest(unittest.TestCase):
    def test_kit32_folder_loads(self):
        data = ca.GroupedMotionData(Path.home()/'ref/amp_groups_kit32', nominal_layout().body_names, window=25)
        self.assertEqual(len(data.clips), 186)
        self.assertEqual(int(data.group_counts[ca.GROUP_INDEX['gap']]), 14548)     # 32 KIT clips + mirrors
        self.assertTrue(bool(data.available[[ca.GROUP_INDEX[g] for g in ca.COMMAND_GROUPS]].all()))

    def test_broken_stairs_up_clips_excluded(self):
        names = nominal_layout().body_names
        full = ca.GroupedMotionData(Path.home()/'ref/amp_groups_kit32', names, window=25)
        data = ca.GroupedMotionData(Path.home()/'ref/amp_groups_kit32', names, window=25,
                                    exclude=ca.BROKEN_STAIRS_UP_CLIPS)
        self.assertEqual(len(data.excluded), 6)
        self.assertEqual(len(data.clips), 180)
        self.assertTrue(all(c.startswith('stairs_climbing_jog_up_start_') for c in data.excluded))
        su = ca.GROUP_INDEX['stairs_up']
        self.assertLess(int(data.group_counts[su]), int(full.group_counts[su]))
        self.assertGreater(int(data.group_counts[su]), 0)


class StyleWeightZeroTest(unittest.TestCase):
    """With style weight 0 the AMP run's rewards (scalar and the 23 AME-2 components) and observations
    equal the exact baseline's: same smoke board, same seed, same policy initialisation."""

    STEPS = 6

    def rollout(self, amp_cfg, foot_clearance_weight=None):
        from ame2_mjlab.learning.runner import TeacherRunner
        from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
        from ame2_mjlab.tasks.g1.environment import Ame2Env
        from ame2_mjlab.tasks.g1.rl_cfg import run_config
        from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
        torch.manual_seed(0)
        cfg = make_env_cfg('lab', smoke_fixture='stair_up')
        cfg.scene.num_envs = 2
        with contextlib.redirect_stdout(io.StringIO()):
            env = RslRlVecEnvWrapper(Ame2Env(cfg, device='cpu'), clip_actions=100.)
        run = dict(run_config('lab').to_dict(), num_envs=2, num_steps_per_env=self.STEPS, max_iterations=2)
        record = dict(obs=[], reward=[], components=[], fed=[], fed_components=[])
        step = env.step

        def recording_step(actions):
            obs, reward, dones, extras = step(actions)
            record['obs'].append({k: v.clone() for k, v in obs.items()})
            record['reward'].append(reward.clone()); record['components'].append(extras['reward_components'].clone())
            return obs, reward, dones, extras
        env.step = recording_step
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                runner = TeacherRunner(env, run, None, 'cpu', amp_cfg=amp_cfg,
                                       foot_clearance_weight=foot_clearance_weight)
            process = runner.alg.process_step

            def recording_process(scalar, dones, extras):
                record['fed'].append(scalar.clone()); record['fed_components'].append(extras['reward_components'].clone())
                return process(scalar, dones, extras)
            runner.alg.process_step = recording_process
            with contextlib.redirect_stdout(io.StringIO()):
                runner.learn(1)
            record['rng_end'] = torch.get_rng_state()
            return record, runner
        finally:
            env.close()

    def test_weight_zero_equals_baseline(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            write_synthetic_dataset(Path(d))
            base, base_runner = self.rollout(None)
            amp, amp_runner = self.rollout(ca.CondAmpCfg(style_weight=0.0, data_dir=d))
        self.assertEqual(amp_runner.reward_names, REWARD_NAMES+('amp_style',))
        self.assertEqual(len(amp['obs']), self.STEPS)
        for i in range(self.STEPS):
            for k, v in base['obs'][i].items():
                torch.testing.assert_close(amp['obs'][i][k], v, atol=0, rtol=0)
            torch.testing.assert_close(amp['reward'][i], base['reward'][i], atol=0, rtol=0)
            torch.testing.assert_close(amp['components'][i], base['components'][i], atol=0, rtol=0)
            torch.testing.assert_close(amp['fed'][i], base['fed'][i], atol=0, rtol=0)
            torch.testing.assert_close(amp['fed_components'][i][:, :23], base['fed_components'][i], atol=0, rtol=0)
            self.assertTrue((amp['fed_components'][i][:, 23] == 0).all())
        # the discriminator update (after PPO's) draws only from its own generator: same global RNG after
        # one full iteration (rollout, PPO update, discriminator update)
        torch.testing.assert_close(amp['rng_end'], base['rng_end'], atol=0, rtol=0)
        # an AMP checkpoint's actor loads into a baseline runner (eval watcher), the strict guard still refuses it
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            path = Path(d)/'model.pt'
            amp_runner.save(path)
            base_runner.load_policy(path)
            for k, v in amp_runner.alg.actor.state_dict().items():
                torch.testing.assert_close(base_runner.alg.actor.state_dict()[k], v, atol=0, rtol=0)
            with self.assertRaises(ValueError):
                base_runner.load(path)


    def test_new_options_at_weight_zero_equal_baseline(self):
        """Progress gate, local terrain routing, clip exclusion and a 0-weight clearance term: the 23
        AME-2 components, observations and global RNG stay the baseline's; two extra components."""
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            write_synthetic_dataset(Path(d))
            base, _ = self.rollout(None)
            cfg = ca.CondAmpCfg(style_weight=0.0, data_dir=d, style_gate='progress', terrain_routing='local')
            new, runner = self.rollout(cfg, foot_clearance_weight=0.0)
        self.assertEqual(runner.reward_names, REWARD_NAMES+('foot_clearance', 'amp_style'))
        for i in range(self.STEPS):
            for k, v in base['obs'][i].items():
                torch.testing.assert_close(new['obs'][i][k], v, atol=0, rtol=0)
            torch.testing.assert_close(new['fed'][i], base['fed'][i], atol=0, rtol=0)
            torch.testing.assert_close(new['fed_components'][i][:, :23], base['fed_components'][i], atol=0, rtol=0)
            self.assertTrue((new['fed_components'][i][:, 23:] == 0).all())
        torch.testing.assert_close(new['rng_end'], base['rng_end'], atol=0, rtol=0)
        self.assertEqual(runner.alg.critic(runner.env.get_observations()).shape[-1], 25)
        g = runner.amp.local_terrain_groups()
        self.assertTrue(set(g.tolist()) <= {-1, ca.GROUP_INDEX['stairs_up'], ca.GROUP_INDEX['stairs_down'],
                                            ca.GROUP_INDEX['gap']})
        self.assertTrue(torch.isfinite(runner.clearance.cost()).all())


if __name__ == '__main__':
    unittest.main()
