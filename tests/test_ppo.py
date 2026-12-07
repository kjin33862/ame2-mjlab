import ast
import copy
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
import torch
from torch import nn
from tensordict import TensorDict
from source_fixtures import A, blob
from ame2_mjlab.learning.storage import RolloutStorage, gae
from ame2_mjlab.learning.ppo import PPO, PPOCfg, bootstrap_components, adaptive_lr, clipped_value_loss
from ame2_mjlab.learning.runner import TeacherRunner, checkpoint_metadata
from ame2_mjlab.learning.models import AME2Model
from ame2_mjlab.mdp.rewards import REWARD_NAMES
from ame2_mjlab.mdp.symmetry import CriticReflection
from ame2_mjlab.tasks.g1.robot import nominal_layout


class TinyActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Linear(100, 29)
        self.log_std = nn.Parameter(torch.zeros(29))
        self.noise_std_type = 'log'
    _update_distribution = AME2Model._update_distribution
    get_output_log_prob = AME2Model.get_output_log_prob
    get_kl_divergence = AME2Model.get_kl_divergence
    output_distribution_params = AME2Model.output_distribution_params
    output_mean = AME2Model.output_mean
    output_std = AME2Model.output_std
    output_entropy = AME2Model.output_entropy
    def forward(self, obs, stochastic_output=False):
        mean = self.mean(obs['teacher_prop'])
        self._update_distribution(mean)
        return self.distribution.sample() if stochastic_output else mean


class TinyCritic(nn.Module):
    def __init__(self):
        super().__init__(); self.linear = nn.Linear(516, 23)
    def forward(self, obs):
        return self.linear(obs['critic'])


def fixed_observation():
    generator = torch.Generator().manual_seed(123)
    return TensorDict(dict(teacher_prop=torch.randn(4, 100, generator=generator),
        teacher_mapping=torch.randn(4, 26, 15, 3, generator=generator),
        critic=torch.randn(4, 516, generator=generator)), batch_size=[4])


def algorithm():
    obs = fixed_observation()
    storage = RolloutStorage(2, obs, REWARD_NAMES)
    return PPO(TinyActor(), TinyCritic(), storage, CriticReflection(nominal_layout()),
               replace(PPOCfg(), num_learning_epochs=2, num_mini_batches=2))


def fill(alg):
    obs = fixed_observation()
    for i in range(2):
        alg.act(obs)
        components = torch.arange(92, dtype=torch.float32).reshape(4, 23)/1000
        alg.process_step(components.sum(-1), torch.tensor([False, True, False, True]),
            dict(reward_components=components, reward_names=REWARD_NAMES, time_outs=torch.tensor([False, True, False, False])))
    with torch.no_grad(): alg.storage.compute_returns(alg.critic(obs))


class PpoTest(unittest.TestCase):
    @unittest.skipUnless(A.exists(), 'Read-only source unavailable')
    def test_gae_against_source_and_sum_before_normalization(self):
        text = blob(A, '34b6fe9', 'rsl_rl/rsl_rl/algorithms/ppo.py')
        cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == 'PPO')
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('compute_returns', '_normalize_advantages')]
        import __future__
        namespace = dict(torch=torch)
        exec(compile(ast.Module([cls], type_ignores=[]), '<AME-2 GAE source>', 'exec', flags=__future__.annotations.compiler_flag), namespace)
        torch.manual_seed(13)
        rewards = torch.randn(5, 4, 23); values = torch.randn_like(rewards)
        dones = torch.rand(5, 4, 1) > .8; last = torch.randn(4, 23)
        st = NS(num_transitions_per_env=5, rewards=rewards, values=values, dones=dones,
                returns=torch.zeros_like(values))
        source = namespace['PPO'](); source.storage = st; source.critic = lambda obs: last
        source.gamma = .99; source.lam = .95; source.normalize_advantage_per_mini_batch = False; source.is_multi_gpu = False
        source.compute_returns(None)
        returns, advantage = gae(rewards, values, dones, last)
        torch.testing.assert_close(returns, st.returns, atol=0, rtol=0)
        torch.testing.assert_close(advantage, st.advantages, atol=0, rtol=0)
        summed_returns, summed_advantage = gae(rewards.sum(-1, keepdim=True), values.sum(-1, keepdim=True), dones, last.sum(-1, keepdim=True))
        torch.testing.assert_close(advantage, summed_advantage)
        self.assertEqual(advantage.shape, (5, 4, 1))
        self.assertAlmostEqual(advantage.std().item(), 1., places=6)

    def test_reward_clone_bootstrap_and_mismatch(self):
        components = torch.arange(92, dtype=torch.float32).reshape(4, 23)/100
        before = components.clone(); values = torch.ones_like(components)
        timeout = torch.tensor([True, False, True, False])
        result = bootstrap_components(components.sum(-1), components, values, timeout)
        torch.testing.assert_close(components, before)
        torch.testing.assert_close(result, before+.99*timeout[:, None])
        with self.assertRaises(AssertionError):
            bootstrap_components(components.sum(-1)+1, components, values, timeout)
        alg = algorithm(); alg.act(fixed_observation())
        with self.assertRaises(ValueError):
            alg.process_step(components.sum(-1), timeout,
                dict(reward_names=REWARD_NAMES[::-1], reward_components=components, time_outs=timeout))

    def test_value_gradient_renorm_and_lr_boundaries(self):
        values = torch.full((4, 23), 20., requires_grad=True)
        loss = clipped_value_loss(values, values.detach(), torch.zeros_like(values))
        self.assertAlmostEqual(loss.item(), 100.)
        loss.backward()
        torch.testing.assert_close(values.grad, torch.full((4, 23), 40/(4*23)*.25))
        self.assertEqual(adaptive_lr(1e-5, .1), 1e-5)
        self.assertEqual(adaptive_lr(1e-3, .001), 1e-3)
        for kl in (0., .005, .02): self.assertEqual(adaptive_lr(.0003, kl), .0003)
        self.assertEqual(adaptive_lr(.0003, .03), .0003/1.5)

    def test_critic_only_augmentation_and_entropy_once(self):
        alg = algorithm(); fill(alg)
        actor_sizes, critic_sizes = [], []
        alg.actor.register_forward_pre_hook(lambda module, args: actor_sizes.append(len(args[0])))
        alg.critic.register_forward_pre_hook(lambda module, args: critic_sizes.append(len(args[0])))
        result = alg.update()
        self.assertEqual(actor_sizes, [4]*4)
        self.assertEqual(critic_sizes, [8]*4)
        self.assertEqual(alg.completed_updates, 1)
        self.assertAlmostEqual(alg.entropy_coef, .004*.9999)
        self.assertEqual(alg.storage.index, 0)
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in result.values()))
        alg.entropy_coef = .001; fill(alg); alg.update()
        self.assertEqual(alg.entropy_coef, .001)

    def test_checkpoint_source_resume_semantics_and_metadata_guard(self):
        torch.manual_seed(44)
        first = algorithm(); fill(first); first.update()
        runner = TeacherRunner.__new__(TeacherRunner)
        runner.alg = first; runner.metadata = checkpoint_metadata(nominal_layout())
        runner.current_learning_iteration = 1; runner.device = 'cpu'
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            path = Path(directory)/'model.pt'
            runner.save(path)
            resumed = algorithm()
            other = TeacherRunner.__new__(TeacherRunner)
            other.alg = resumed; other.metadata = runner.metadata; other.device = 'cpu'
            rng_before = torch.get_rng_state().clone()
            other.load(path)
            self.assertEqual(other.current_learning_iteration, 1)
            torch.testing.assert_close(torch.get_rng_state(), rng_before, atol=0, rtol=0)
            for kind in ('actor', 'critic'):
                for key, value in first.state_dict()[kind].items():
                    torch.testing.assert_close(resumed.state_dict()[kind][key], value, atol=0, rtol=0)
            # Source load leaves scheduler/entropy scalars at constructor values.
            self.assertEqual(resumed.entropy_coef, resumed.cfg.entropy_coef)
            self.assertEqual(resumed.learning_rate, resumed.cfg.learning_rate)
            self.assertEqual(resumed.optimizer.param_groups[0]['lr'], first.optimizer.param_groups[0]['lr'])
            other.metadata = {**runner.metadata, 'reward_names': list(reversed(REWARD_NAMES))}
            with self.assertRaises(ValueError): other.load(path)


    def test_runner_synthetic_rollout_logs_environment_metrics(self):
        class Environment:
            def get_observations(self): return fixed_observation()
            def step(self, actions):
                components = torch.full((4, 23), .01)
                return fixed_observation(), components.sum(-1), torch.zeros(4, dtype=torch.bool), dict(
                    reward_components=components, reward_names=REWARD_NAMES, time_outs=torch.zeros(4, dtype=torch.bool),
                    log={'Log/TerrainLevel/Terrain_stones': torch.tensor(2.), 'Log/SuccessRate/Terrain_stones': .5})
        class Writer:
            def __init__(self): self.keys = []; self.closed = False
            def add_scalar(self, key, value, step): self.keys.append(key)
            def close(self): self.closed = True
        runner = TeacherRunner.__new__(TeacherRunner)
        runner.env = Environment(); runner.alg = algorithm(); runner.storage = runner.alg.storage
        runner.cfg = dict(num_steps_per_env=2, save_interval=2000)
        runner.current_learning_iteration = 0; runner.log_dir = None; runner.device = 'cpu'; runner.writer = Writer()
        runner.learn(1)
        self.assertEqual(runner.current_learning_iteration, 1)
        self.assertIn('Log/TerrainLevel/Terrain_stones', runner.writer.keys)
        self.assertIn('Log/SuccessRate/Terrain_stones', runner.writer.keys)
        self.assertTrue(runner.writer.closed)


class MicroBatchEquivalenceTest(unittest.TestCase):
    """Gradient accumulation over micro-batches must reproduce the minibatch update."""

    def _pair(self, chunks=3, **cfg):
        from ame2_mjlab.learning.models import build_models
        torch.manual_seed(0)
        actor, critic = build_models(516, 'cpu')
        obs = fixed_observation()
        storage = RolloutStorage(2, obs, REWARD_NAMES)
        alg = PPO(actor, critic, storage, CriticReflection(nominal_layout()),
                  replace(PPOCfg(), num_learning_epochs=2, num_mini_batches=2, **cfg))
        fill(alg)
        other = copy.deepcopy(alg)
        other.micro_batches = chunks
        return alg, other

    @staticmethod
    def _first_step_grads(alg):
        """Clone all gradients at the first optimizer step (before optimizer scaling)."""
        captured, step = [], alg.optimizer.step
        def record(*args, **kw):
            if not captured:
                captured.append([q.grad.detach().clone() for q in list(alg.actor.parameters())+list(alg.critic.parameters())])
            return step(*args, **kw)
        alg.optimizer.step = record
        return captured

    def _check(self, chunks=3, **cfg):
        a, b = self._pair(chunks, **cfg)
        ga, gb = self._first_step_grads(a), self._first_step_grads(b)
        torch.manual_seed(7); ma = a.update()
        expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(7); mb = b.update()
        torch.testing.assert_close(torch.get_rng_state(), expected_rng, atol=0, rtol=0)
        self.assertAlmostEqual(a.learning_rate, b.learning_rate, places=12)
        for k in ma:
            self.assertAlmostEqual(ma[k], mb[k], delta=1e-5*max(1., abs(ma[k])))
        names = [n for n, _ in a.actor.named_parameters()]+[n for n, _ in a.critic.named_parameters()]
        for name, x, y in zip(names, ga[0], gb[0]):
            scale = max(x.abs().max().item(), 1e-12)
            self.assertLess((x-y).abs().max().item()/scale, 1e-4, name)

    def test_chunked_update_matches_minibatch_update(self):
        self._check()

    def test_sixteen_chunks_match_minibatch_update(self):
        """The lab launch uses 16 micro-batches (memory only)."""
        self._check(16)
        self._check(16, renorm_max_value_loss=1e-6)

    def test_chunked_update_matches_with_value_loss_renorm(self):
        self._check(renorm_max_value_loss=1e-6)

    def test_minibatch_log_matches_between_paths(self):
        a, b = self._pair()
        torch.manual_seed(7); a.update()
        torch.manual_seed(7); b.update()
        self.assertEqual(len(a.minibatch_log), 4)          # 2 epochs x 2 minibatches
        for (ka, la), (kb, lb) in zip(a.minibatch_log, b.minibatch_log):
            self.assertAlmostEqual(ka, kb, delta=1e-6*max(1., abs(ka)))
            self.assertEqual(la, lb)
        self.assertEqual(a.minibatch_log[-1][1], a.learning_rate)
