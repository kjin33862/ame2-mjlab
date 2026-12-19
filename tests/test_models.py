import ast
import copy
import unittest
import torch
from tensordict import TensorDict
from source_fixtures import A, blob
from ame2_mjlab.learning.models import AME2Model, MoEModel, build_models


def observations():
    torch.manual_seed(197)
    return TensorDict({'teacher_prop': torch.randn(2, 100), 'teacher_mapping': torch.randn(2, 26, 15, 3),
                       'critic': torch.randn(2, 516)}, batch_size=[2])


class ModelsTest(unittest.TestCase):
    def test_real_shapes_architecture_and_backward(self):
        actor, critic = build_models(516)
        obs = observations()
        sizes = []
        hook = actor.mha.register_forward_pre_hook(lambda module, args: sizes.append(args[1].shape))
        mean = actor(obs)
        hook.remove()
        self.assertEqual(mean.shape, (2, 29))
        self.assertEqual(sizes[0], (2, 390, 96))
        self.assertEqual(actor.mha.num_heads, 32)
        self.assertEqual(len(critic.experts), 16)
        values = critic(obs)
        self.assertEqual(values.shape, (2, 23))
        actor._update_distribution(mean)
        torch.testing.assert_close(actor.output_std, torch.ones(2, 29))
        loss = -actor.get_output_log_prob(torch.zeros_like(mean)).mean()-.004*actor.output_entropy.mean()+values.square().mean()
        loss.backward()
        for model in (actor, critic):
            self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertFalse(any('Norm' in type(module).__name__ for module in model.modules()))
        torch.testing.assert_close(actor.get_kl_divergence(actor.output_distribution_params, actor.output_distribution_params), torch.zeros(2))

    @unittest.skipUnless(A.exists(), 'Read-only source unavailable')
    def test_weight_transfer_outputs_against_source(self):
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.distributions import Normal
        from rsl_rl.utils import unpad_trajectories
        namespace = dict(torch=torch, nn=nn, F=F, Normal=Normal, TensorDict=TensorDict,
                         copy=copy, unpad_trajectories=unpad_trajectories)
        helpers = blob(A, '34b6fe9', 'rsl_rl/rsl_rl/modules/ame2_modules.py')
        exec(helpers, namespace)
        text = blob(A, '34b6fe9', 'rsl_rl/rsl_rl/models/AME2_models.py')
        nodes = [n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name in ('AME2Model', 'MoEModel')]
        import __future__
        exec(compile(ast.Module(nodes, type_ignores=[]), '<AME-2 source models>', 'exec',
                     flags=__future__.annotations.compiler_flag), namespace)
        obs = observations()
        groups = {'actor': ['teacher_prop', 'teacher_mapping'], 'critic': ['critic']}
        torch.manual_seed(984)
        actor, critic = build_models(516)
        torch.manual_seed(984)
        original_actor = namespace['AME2Model'](obs, groups, 'actor', 29, stochastic=True, noise_std_type='log')
        original_critic = namespace['MoEModel'](obs, groups, 'critic', 23)
        # No weight transfer: compare every fresh layer, bias and log_std with the
        # same source constructor RNG stream. Exact tensors imply equal distributions.
        for local, source in ((actor, original_actor), (critic, original_critic)):
            self.assertEqual(list(local.state_dict()), list(source.state_dict()))
            for name, value in local.state_dict().items():
                torch.testing.assert_close(value, source.state_dict()[name], atol=0, rtol=0, msg=name)
                if value.numel() > 1:
                    torch.testing.assert_close(value.std(), source.state_dict()[name].std(), atol=0, rtol=0)
        original_actor.load_state_dict(actor.state_dict())
        original_critic.load_state_dict(critic.state_dict())
        torch.testing.assert_close(actor(obs), original_actor(obs), atol=0, rtol=0)
        torch.testing.assert_close(critic(obs), original_critic(obs), atol=0, rtol=0)
        with torch.no_grad():
            a, weights = actor(obs, return_attention=True)
            b, expected_weights = original_actor(obs, return_attention=True)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(weights, expected_weights, atol=0, rtol=0)
        self.assertEqual(weights.shape, (2, 390))

    def test_jit_after_sampling_and_no_onnx_claim(self):
        actor, _ = build_models(516)
        actor.eval()
        obs = observations()
        actor(obs, stochastic_output=True)  # Normal exists before export.
        wrapper = torch.jit.script(actor.as_jit().eval())
        with torch.no_grad():
            result, attention, global_feature = wrapper(obs['teacher_prop'], obs['teacher_mapping'])
            expected = actor(obs)
        torch.testing.assert_close(result, expected)
        self.assertEqual(attention.shape, (2, 96))
        self.assertEqual(global_feature.shape, (2, 64))
        with self.assertRaises(NotImplementedError):
            actor.as_onnx(False)
