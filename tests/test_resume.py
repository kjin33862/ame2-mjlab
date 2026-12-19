"""Checkpoints: everything a continued run needs round-trips; emergency checkpoints on a stop
or exception (never on NaN/inf); checkpoint retention; the supervisor's choice of checkpoint."""
import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import torch
import warp as wp
wp.config.kernel_cache_dir = '/tmp/ame2-warp'

from ame2_mjlab.learning.runner import prune_checkpoints

spec = importlib.util.spec_from_file_location('supervisor', Path(__file__).parents[1]/'scripts'/'supervisor.py')
supervisor = importlib.util.module_from_spec(spec); spec.loader.exec_module(supervisor)


def assert_tree_equal(test, a, b, path=''):
    if isinstance(a, dict):
        test.assertEqual(set(a), set(b), path)
        for k in a:
            assert_tree_equal(test, a[k], b[k], f'{path}/{k}')
    elif isinstance(a, (list, tuple)):
        test.assertEqual(len(a), len(b), path)
        for i, (x, y) in enumerate(zip(a, b)):
            assert_tree_equal(test, x, y, f'{path}[{i}]')
    elif torch.is_tensor(a):
        torch.testing.assert_close(b.cpu(), a.cpu(), atol=0, rtol=0, msg=path)
    else:
        test.assertEqual(a, b, path)


class ResumeTest(unittest.TestCase):
    def make(self, log_dir):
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
        run = dict(run_config('lab').to_dict(), num_envs=2, num_steps_per_env=4, max_iterations=10, save_interval=1)
        with contextlib.redirect_stdout(io.StringIO()):
            runner = TeacherRunner(env, run, str(log_dir), 'cpu')
        return runner, env

    def test_round_trip_emergency_and_nan(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            tmp = Path(tmp); log = tmp/'run'
            a, env_a = self.make(log)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    a.learn(2)
                ckpt = torch.load(log/'model_2.pt', map_location='cpu', weights_only=False)
                # the checkpoint holds the trainer's live state
                assert_tree_equal(self, a.alg.state_dict(), ckpt['algorithm'])
                self.assertEqual(ckpt['iteration'], 2)
                for k in ('torch', 'numpy', 'python'):
                    self.assertIn(k, ckpt['rng'])
                self.assertEqual(set(ckpt['env_state']), {'common_step_counter', 'terrain_levels', 'success_ema'})
            finally:
                env_a.close()
            b, env_b = self.make(log)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    b.load(log/'model_2.pt', continue_run=True)
                # policy, 23-head critic, Muon/AdamW state, LR and entropy scalars
                assert_tree_equal(self, ckpt['algorithm']['actor'], b.alg.actor.state_dict())
                assert_tree_equal(self, ckpt['algorithm']['critic'], b.alg.critic.state_dict())
                self.assertEqual(b.alg.critic(env_b.get_observations()).shape[-1], 23)
                assert_tree_equal(self, ckpt['algorithm']['optimizer'], b.alg.optimizer.state_dict())
                self.assertEqual((b.alg.learning_rate, b.alg.entropy_coef),
                                 (ckpt['algorithm']['learning_rate'], ckpt['algorithm']['entropy_coef']))
                # curricula / terrain / schedule counter, iteration, RNG
                raw = env_b.unwrapped
                self.assertEqual(raw.common_step_counter, ckpt['env_state']['common_step_counter'])
                torch.testing.assert_close(raw.scene.terrain.terrain_levels.cpu(), ckpt['env_state']['terrain_levels'])
                torch.testing.assert_close(raw.ame2_ladder.success_ema.cpu(), ckpt['env_state']['success_ema'])
                self.assertEqual(b.current_learning_iteration, 2)
                torch.testing.assert_close(torch.get_rng_state(), ckpt['rng']['torch'], atol=0, rtol=0)
                # the continued run trains on
                with contextlib.redirect_stdout(io.StringIO()):
                    b.learn(1)
                self.assertTrue((log/'model_3.pt').exists())
                # an exception mid-update writes an emergency checkpoint marked 'update'
                update = b.alg.update
                b.alg.update = lambda: (_ for _ in ()).throw(RuntimeError('boom'))
                with self.assertRaises(RuntimeError), contextlib.redirect_stdout(io.StringIO()):
                    b.learn(1)
                em = torch.load(log/'emergency_3.pt', map_location='cpu', weights_only=False)
                self.assertEqual(em['emergency']['phase'], 'update')
                self.assertIn('boom', em['emergency']['reason'])
                self.assertEqual(em['iteration'], 3)
                # NaN/inf: nothing is saved
                b.alg.update = update
                step = env_b.step
                env_b.step = lambda actions: (_ for _ in ()).throw(FloatingPointError('Non-finite environment transition'))
                before = sorted(p.name for p in log.glob('*.pt'))
                with self.assertRaises(FloatingPointError), contextlib.redirect_stdout(io.StringIO()):
                    b.learn(1)
                self.assertEqual(sorted(p.name for p in log.glob('*.pt')), before)
                env_b.step = step
                # the supervisor's validation accepts these checkpoints
                v = supervisor.validate(log/'model_3.pt')
                self.assertTrue(v['valid']); self.assertEqual(v['iteration'], 3)
                v = supervisor.validate(log/'emergency_3.pt')
                self.assertEqual((v['kind'], v['phase']), ('emergency', 'update'))
            finally:
                env_b.close()


class PruneTest(unittest.TestCase):
    def files(self, d, names):
        for n in names:
            (d/n).write_bytes(b'x')

    def test_keep_1000s_two_most_recent_and_emergency(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            d = Path(d)
            self.files(d, [f'model_{i}.pt' for i in range(250, 2501, 250)]+['emergency_1869.pt', 'model_500.pt'])
            with contextlib.redirect_stdout(io.StringIO()):
                prune_checkpoints(d, free_bytes=lambda: 10**12)
            self.assertEqual(sorted(p.name for p in d.glob('*.pt')),
                             ['emergency_1869.pt', 'model_1000.pt', 'model_2000.pt', 'model_2250.pt', 'model_2500.pt'])

    def test_low_disk_deletes_oldest_non_1000_never_the_two_most_recent(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            d = Path(d)
            self.files(d, ['model_1000.pt', 'emergency_1100.pt', 'emergency_1869.pt', 'model_2000.pt',
                           'model_2250.pt', 'model_2500.pt'])
            with contextlib.redirect_stdout(io.StringIO()):
                prune_checkpoints(d, free_bytes=lambda: 0)          # never enough space
            self.assertEqual(sorted(p.name for p in d.glob('*.pt')),
                             ['model_1000.pt', 'model_2000.pt', 'model_2250.pt', 'model_2500.pt'])
            self.files(d, ['emergency_1100.pt', 'emergency_1869.pt'])
            freed = iter([0, 10**12])
            with contextlib.redirect_stdout(io.StringIO()):
                prune_checkpoints(d, free_bytes=lambda: next(freed, 10**12))
            self.assertEqual(sorted(p.name for p in d.glob('*.pt')),        # one deletion was enough
                             ['emergency_1869.pt', 'model_1000.pt', 'model_2000.pt', 'model_2250.pt', 'model_2500.pt'])


class SupervisorChoiceTest(unittest.TestCase):
    def info(self, kind, it, valid=True, phase=None):
        return dict(path=f'{kind}_{it}.pt', kind=kind, iteration=it, valid=valid, phase=phase)

    def test_choice(self):
        c = supervisor.choose_checkpoint
        base = [self.info('model', 1000), self.info('model', 1500), self.info('model', 1750, valid=False)]
        self.assertEqual(c(base)['path'], 'model_1500.pt')                                  # newest valid
        em = base+[self.info('emergency', 1869, phase='logging')]
        self.assertEqual(c(em)['path'], 'emergency_1869.pt')                                # newer emergency
        self.assertEqual(c(em, nan_failure=True)['path'], 'model_1500.pt')                  # after NaN/inf
        mid = base+[self.info('emergency', 1869, phase='update')]
        self.assertEqual(c(mid)['path'], 'model_1500.pt')                                   # mid-update: skipped
        old = base+[self.info('emergency', 1400, phase='rollout')]
        self.assertEqual(c(old)['path'], 'model_1500.pt')                                   # not newer
        self.assertEqual(c(em, before=1869)['path'], 'model_1500.pt')                       # same failure twice
        self.assertEqual(c(em, before=1500)['path'], 'model_1000.pt')
        self.assertIsNone(c([self.info('model', 1000, valid=False)]))

    def test_failure_signature(self):
        tail = 'iteration 1869 ...\nTraceback\nRuntimeError: Stop rule: tunnelling: x deeper than 0.2 m at iteration 1869\n'
        s = supervisor.failure_signature(tail, 1)
        self.assertEqual(s, supervisor.failure_signature(tail.replace('1869', '1870'), 1))
        self.assertFalse(supervisor.is_nan_failure(s))
        self.assertTrue(supervisor.is_nan_failure(supervisor.failure_signature(
            'FloatingPointError: Non-finite environment transition', 1)))
        self.assertEqual(supervisor.failure_signature('killed', -9), 'exit code -9')

    def test_trainer_command(self):
        from types import SimpleNamespace
        a = SimpleNamespace(python='py', snapshot='/snap', micro_batches=2, max_iterations=10000, save_interval=250,
                            extra_args="--max-init-terrain-level 3 --wandb-id 'x y'")
        fresh = supervisor.trainer_command(a, '/logs/run1', 'run1_fresh', None)
        self.assertNotIn('--resume', fresh)
        self.assertEqual(fresh[fresh.index('--max-init-terrain-level')+1], '3')
        self.assertEqual(fresh[fresh.index('--wandb-id')+1], 'x y')                         # shell-split
        self.assertEqual(fresh[fresh.index('--wandb-group')+1], 'run1')
        res = supervisor.trainer_command(a, '/logs/run1', 'run1_resume500', self.info('model', 500))
        self.assertEqual(res[-3:], ['--resume', 'model_500.pt', '--continue-run'])
        self.assertEqual(res[:-3], fresh[:fresh.index('--wandb-name')+1]+['run1_resume500']+fresh[fresh.index('--log-dir'):])
        a.extra_args = ''
        self.assertNotIn('--max-init-terrain-level', supervisor.trainer_command(a, '/logs/run1', 'n', None))


if __name__ == '__main__':
    unittest.main()
