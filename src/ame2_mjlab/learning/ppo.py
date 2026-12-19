# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Local AME-2 teacher PPO: Muon, fp32, per-term values, critic-only reflection."""
from dataclasses import dataclass
from itertools import chain
import torch
from tensordict import TensorDict
from .muon import Muon


@dataclass(frozen=True)
class PPOCfg:
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1e-3
    clip_param: float = .2
    desired_kl: float = .01
    value_loss_coef: float = 1.
    max_grad_norm: float = 1.
    gamma: float = .99
    lam: float = .95
    entropy_coef: float = .004
    ent_coef_decay: float = .9999
    min_ent_coef: float = .001
    renorm_max_value_loss: float = 100.
    optimizer: str = 'Muon'
    precision: str = 'fp32'


def bootstrap_components(scalar_reward, components, values, time_outs, gamma=.99):
    if components.shape != values.shape:
        raise ValueError('Reward components and value-head shapes differ')
    torch.testing.assert_close(components.sum(-1), scalar_reward, rtol=1e-5, atol=1e-5)
    return components.clone()+gamma*values*time_outs[:, None].to(values.dtype)


def adaptive_lr(lr, kl, target=.01):
    if kl > 2*target:
        return max(1e-5, lr/1.5)
    if 0 < kl < target/2:
        return min(1e-3, lr*1.5)
    return lr


def clipped_value_loss(values, old_values, returns, clip=.2, renorm=100.):
    clipped = old_values+(values-old_values).clamp(-clip, clip)
    loss = torch.maximum((values-returns).square(), (clipped-returns).square()).mean()
    if loss.detach().item() > renorm:
        loss = loss*(renorm/loss.detach())
    return loss


class PPO:
    def __init__(self, actor, critic, storage, reflection, cfg=PPOCfg()):
        if cfg.optimizer not in ('Muon', 'Adam') or cfg.precision != 'fp32':
            raise ValueError('Expected Muon or Adam, with fp32 precision')
        self.actor, self.critic, self.storage = actor, critic, storage
        self.reflection, self.cfg = reflection, cfg
        self.learning_rate = cfg.learning_rate
        self.minibatch_log = []
        self.entropy_coef = cfg.entropy_coef
        self.completed_updates = 0
        optimizer_cls = Muon if cfg.optimizer == 'Muon' else torch.optim.Adam
        self.optimizer = optimizer_cls(chain(actor.parameters(), critic.parameters()), lr=self.learning_rate)
        self.pending = None
        # Runtime memory option, not a PPO setting: each minibatch's gradient is accumulated
        # over this many chunks. The gradient equals the unchunked one (up to fp32 summation
        # order): minibatch-wide KL and value-loss renorm are computed first, in no-grad chunks.
        self.micro_batches = 1

    @torch.no_grad()
    def act(self, obs):
        actions = self.actor(obs, stochastic_output=True)
        values = self.critic(obs)
        self.pending = (obs, actions, values, self.actor.get_output_log_prob(actions),
                        self.actor.output_distribution_params)
        return actions

    @torch.no_grad()
    def process_step(self, scalar_reward, dones, extras):
        if tuple(extras['reward_names']) != self.storage.reward_names:
            raise ValueError('Ordered reward names changed')
        obs, actions, values, log_prob, params = self.pending
        rewards = bootstrap_components(scalar_reward, extras['reward_components'], values, extras['time_outs'], self.cfg.gamma)
        self.storage.add(obs, actions, values, log_prob, params, rewards, dones)
        self.pending = None

    def update(self):
        cfg = self.cfg
        metrics = dict(value=0., surrogate=0., entropy=0.)
        self.minibatch_log = []          # (KL, LR after the adaptive step) per minibatch; logging only
        for batch in self.storage.batches(cfg.num_mini_batches, cfg.num_learning_epochs):
            if self.micro_batches > 1:
                self._update_chunked(batch, metrics)
                continue
            # The actor sees the original batch only. Only the critic is doubled.
            original = batch.observations['critic']
            critic_obs = TensorDict({'critic': torch.cat((original, self.reflection(original)), 0)},
                                    batch_size=[len(original)*2], device=original.device)
            old_values = batch.values.repeat(2, 1)
            returns = batch.returns.repeat(2, 1)
            self.actor(batch.observations, stochastic_output=True)
            log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(critic_obs)
            with torch.no_grad():
                kl = self.actor.get_kl_divergence(batch.old_params, self.actor.output_distribution_params).mean().item()
                self.learning_rate = adaptive_lr(self.learning_rate, kl, cfg.desired_kl)
                for group in self.optimizer.param_groups:
                    group['lr'] = self.learning_rate
                self.minibatch_log.append((kl, self.learning_rate))
            ratio = torch.exp(log_prob-batch.old_log_prob.squeeze(-1))
            advantage = batch.advantages.squeeze(-1)
            surrogate = torch.maximum(-advantage*ratio, -advantage*ratio.clamp(1-cfg.clip_param, 1+cfg.clip_param)).mean()
            value_loss = clipped_value_loss(values, old_values, returns, cfg.clip_param, cfg.renorm_max_value_loss)
            entropy = self.actor.output_entropy.mean()
            loss = surrogate+cfg.value_loss_coef*value_loss-self.entropy_coef*entropy
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
            self.optimizer.step()
            metrics['value'] += value_loss.item()
            metrics['surrogate'] += surrogate.item()
            metrics['entropy'] += entropy.item()
        self.storage.clear()
        self.completed_updates += 1
        self.entropy_coef = max(cfg.min_ent_coef, self.entropy_coef*cfg.ent_coef_decay)
        return {k: v/(cfg.num_learning_epochs*cfg.num_mini_batches) for k, v in metrics.items()}

    def _critic_terms(self, batch, idx):
        """Unreduced clipped value-loss elements for the original+mirrored rows idx."""
        original = batch.observations['critic'][idx]
        critic_obs = TensorDict({'critic': torch.cat((original, self.reflection(original)), 0)},
                                batch_size=[len(original)*2], device=original.device)
        values = self.critic(critic_obs)
        old_values = batch.values[idx].repeat(2, 1)
        returns = batch.returns[idx].repeat(2, 1)
        clipped = old_values+(values-old_values).clamp(-self.cfg.clip_param, self.cfg.clip_param)
        return torch.maximum((values-returns).square(), (clipped-returns).square())

    def _update_chunked(self, batch, metrics):
        """Same loss/gradient as one minibatch step, accumulated over self.micro_batches chunks."""
        cfg = self.cfg
        n = len(batch.actions)
        chunks = torch.arange(n, device=batch.actions.device).tensor_split(min(n, self.micro_batches))
        # Pass 1 (no grad): minibatch-wide KL for the adaptive LR and the value loss for renorm.
        with torch.no_grad():
            kl_sum, value_sum, value_count = 0., 0., 0
            for idx in chunks:
                old = tuple(v[idx] for v in batch.old_params)
                self._actor_distribution(batch.observations[idx])
                kl_sum += self.actor.get_kl_divergence(old, self.actor.output_distribution_params).sum().item()
                terms = self._critic_terms(batch, idx)
                value_sum += terms.sum().item(); value_count += terms.numel()
            kl = kl_sum/n
            self.learning_rate = adaptive_lr(self.learning_rate, kl, cfg.desired_kl)
            for group in self.optimizer.param_groups:
                group['lr'] = self.learning_rate
            self.minibatch_log.append((kl, self.learning_rate))
            full_value = value_sum/value_count
            scale = cfg.renorm_max_value_loss/full_value if full_value > cfg.renorm_max_value_loss else 1.
        # Match the source's one unused full-minibatch Normal sample, including RNG advancement.
        torch.normal(torch.zeros_like(batch.actions), torch.ones_like(batch.actions))
        # Pass 2: accumulate each chunk's share of the minibatch-mean loss.
        self.optimizer.zero_grad()
        surrogate_sum = entropy_sum = 0.
        for idx in chunks:
            self._actor_distribution(batch.observations[idx])
            log_prob = self.actor.get_output_log_prob(batch.actions[idx])
            ratio = torch.exp(log_prob-batch.old_log_prob[idx].squeeze(-1))
            advantage = batch.advantages[idx].squeeze(-1)
            surrogate = torch.maximum(-advantage*ratio, -advantage*ratio.clamp(1-cfg.clip_param, 1+cfg.clip_param)).sum()
            value = self._critic_terms(batch, idx).sum()*scale
            entropy = self.actor.output_entropy.sum()
            loss = surrogate/n+cfg.value_loss_coef*value/value_count-self.entropy_coef*entropy/n
            loss.backward()
            surrogate_sum += surrogate.item(); entropy_sum += entropy.item()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
        self.optimizer.step()
        metrics['value'] += full_value*scale
        metrics['surrogate'] += surrogate_sum/n
        metrics['entropy'] += entropy_sum/n

    def _actor_distribution(self, obs):
        """Actor forward that builds the action distribution without drawing a sample."""
        mean = self.actor(obs, stochastic_output=False)
        self.actor._update_distribution(mean)

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(), optimizer=self.optimizer.state_dict(),
                    learning_rate=self.learning_rate, entropy_coef=self.entropy_coef,
                    completed_updates=self.completed_updates, optimizer_name=self.cfg.optimizer, precision='fp32')

    def load_state_dict(self, state):
        if state['optimizer_name'] != self.cfg.optimizer or state['precision'] != 'fp32':
            raise ValueError('Optimizer/precision checkpoint mismatch')
        self.actor.load_state_dict(state['actor'])
        self.critic.load_state_dict(state['critic'])
        self.optimizer.load_state_dict(state['optimizer'])
        # Source PPO.load restores optimizer tensors/groups, but does not restore
        # the adaptive scheduler scalar or entropy coefficient. Preserve that behavior.
        self.completed_updates = state['completed_updates']
