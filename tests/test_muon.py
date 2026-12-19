"""CPU comparison with the pinned source; only its explicit bf16 cast is adapted."""
import io
from dataclasses import replace
import unittest
import torch
from source_fixtures import A, blob
from test_ppo import algorithm, fill, TinyActor, TinyCritic
from ame2_mjlab.learning.muon import Muon
from ame2_mjlab.learning.ppo import PPO, adaptive_lr


class MuonTest(unittest.TestCase):
    @unittest.skipUnless(A.exists(), 'Read-only source unavailable')
    def test_source_steps_fp32(self):
        source = blob(A, '34b6fe9', 'rsl_rl/rsl_rl/utils/muon.py')
        self.assertEqual(source.count('update.bfloat16()'), 1)
        namespace = {}
        exec(source.replace('update.bfloat16()', 'update.float()'), namespace)
        for options in ({}, dict(weight_decay=.1, nesterov=False, ns_steps=3)):
            torch.manual_seed(331)
            shapes = [(7, 3), (3, 7), (4, 2, 3, 3), (7,), (), (2, 2)]
            params = [torch.nn.Parameter(torch.randn(shape)) for shape in shapes]
            refs = [torch.nn.Parameter(p.detach().clone()) for p in params]
            local, reference = Muon(params, **options), namespace['Muon'](refs, **options)
            for step in range(4):
                for i, (p, q) in enumerate(zip(params, refs)):
                    p.grad = torch.randn_like(p) if i != 5 else None
                    q.grad = p.grad.clone() if p.grad is not None else None
                lr = adaptive_lr(.001, .03 if step % 2 else .001)
                for opt in (local, reference):
                    for group in opt.param_groups: group['lr'] = lr
                    opt.step()
                for p, q in zip(params, refs):
                    torch.testing.assert_close(p, q, atol=0, rtol=0)
                    for key, value in local.state[p].items():
                        expected = reference.state[q][key]
                        if isinstance(value, torch.Tensor):
                            torch.testing.assert_close(value, expected, atol=0, rtol=0)
                        else: self.assertEqual(value, expected)

    def test_groups_settings_and_adaptive_lr_in_both_paths(self):
        for chunks in (1, 3):
            alg = algorithm(); alg.micro_batches = chunks
            params = list(alg.actor.parameters()) + list(alg.critic.parameters())
            groups = alg.optimizer.param_groups
            self.assertEqual(len(groups), 2)
            for group, matrix in zip(groups, (True, False)):
                self.assertEqual([id(p) for p in group['params']], [id(p) for p in params if (p.ndim >= 2) == matrix])
                for key, expected in dict(lr=.001, weight_decay=0., momentum=.95, nesterov=True,
                                          ns_steps=5, adamw_betas=(.9, .999), adamw_eps=1e-8).items():
                    self.assertEqual(group[key], expected)
            fill(alg)
            with torch.no_grad(): alg.actor.mean.bias.add_(1.)  # force KL above target
            observed = []
            step = alg.optimizer.step
            def record():
                observed.append([g['lr'] for g in groups])
                return step()
            alg.optimizer.step = record
            alg.update()
            self.assertLess(observed[0][0], .001)
            self.assertEqual(observed, [[lr, lr] for _, lr in alg.minibatch_log])

    def test_resume_state_and_optimizer_type_guard(self):
        first = algorithm(); fill(first); first.update()
        first.learning_rate = .0002; first.entropy_coef = .002
        buffer = io.BytesIO()
        torch.save(first.state_dict(), buffer)
        buffer.seek(0)
        state = torch.load(buffer, weights_only=False)
        resumed = algorithm(); resumed.load_state_dict(state)
        self.assertEqual(resumed.learning_rate, .001)
        self.assertEqual(resumed.entropy_coef, .004)
        self.assertEqual(resumed.optimizer.state_dict()['param_groups'], state['optimizer']['param_groups'])
        for key, values in state['optimizer']['state'].items():
            for name, value in values.items():
                actual = resumed.optimizer.state_dict()['state'][key][name]
                if isinstance(value, torch.Tensor): torch.testing.assert_close(value, actual, atol=0, rtol=0)
                else: self.assertEqual(value, actual)
        # With identical explicit gradients, loaded momentum/moments give the same next step.
        for p, q in zip(list(first.actor.parameters()) + list(first.critic.parameters()),
                        list(resumed.actor.parameters()) + list(resumed.critic.parameters())):
            p.grad = torch.full_like(p, .03); q.grad = p.grad.clone()
        first.optimizer.step(); resumed.optimizer.step()
        for p, q in zip(list(first.actor.parameters()) + list(first.critic.parameters()),
                        list(resumed.actor.parameters()) + list(resumed.critic.parameters())):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
        adam = PPO(TinyActor(), TinyCritic(), first.storage, first.reflection,
                   replace(first.cfg, optimizer='Adam'))
        with self.assertRaisesRegex(ValueError, 'mismatch'): adam.load_state_dict(state)
        with self.assertRaisesRegex(ValueError, 'mismatch'): resumed.load_state_dict(adam.state_dict())
