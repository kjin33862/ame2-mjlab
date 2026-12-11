"""Terrain-conditioned AMP (learning/cond_amp.py): rules, data, critic widening, and the guarantee that
with style weight 0 the rewards and observations equal the exact AME-2 baseline."""
import contextlib
import io
import json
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


@unittest.skipUnless((Path.home()/'ref/amp_groups_kit32/index.json').exists(), 'local motion data not present')
class LocalDataTest(unittest.TestCase):
    def test_kit32_folder_loads(self):
        data = ca.GroupedMotionData(Path.home()/'ref/amp_groups_kit32', nominal_layout().body_names, window=25)
        self.assertEqual(len(data.clips), 186)
        self.assertEqual(int(data.group_counts[ca.GROUP_INDEX['gap']]), 14548)     # 32 KIT clips + mirrors
        self.assertTrue(bool(data.available[[ca.GROUP_INDEX[g] for g in ca.COMMAND_GROUPS]].all()))


class StyleWeightZeroTest(unittest.TestCase):
    """With style weight 0 the AMP run's rewards (scalar and the 23 AME-2 components) and observations
    equal the exact baseline's: same smoke board, same seed, same policy initialisation."""

    STEPS = 6

    def rollout(self, amp_cfg):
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
                runner = TeacherRunner(env, run, None, 'cpu', amp_cfg=amp_cfg)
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


if __name__ == '__main__':
    unittest.main()
