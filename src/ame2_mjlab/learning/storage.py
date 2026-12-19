# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Teacher-only local rollout storage adapted from AME-2 RSL-RL."""
from types import SimpleNamespace
import torch
from tensordict import TensorDict


def gae(rewards, values, dones, last_values, gamma=.99, lam=.95):
    returns = torch.zeros_like(values)
    advantage = 0
    for step in reversed(range(len(rewards))):
        next_values = last_values if step == len(rewards)-1 else values[step+1]
        live = 1.-dones[step].float()
        delta = rewards[step]+live*gamma*next_values-values[step]
        advantage = delta+live*gamma*lam*advantage
        returns[step] = advantage+values[step]
    combined = (returns-values).sum(-1, keepdim=True)
    combined = (combined-combined.mean())/(combined.std()+1e-8)
    return returns, combined


class RolloutStorage:
    def __init__(self, steps, obs, reward_names):
        self.reward_names = tuple(reward_names)
        self.steps, self.num_envs = steps, obs.batch_size[0]
        self.device = obs.device or obs['critic'].device
        self.observations = TensorDict({k: torch.zeros(steps, *v.shape, device=self.device) for k, v in obs.items()},
                                       batch_size=[steps, self.num_envs], device=self.device)
        shape = (steps, self.num_envs)
        self.rewards = torch.zeros(*shape, len(reward_names), device=self.device)
        self.values = torch.zeros_like(self.rewards)
        self.returns = torch.zeros_like(self.rewards)
        self.advantages = torch.zeros(*shape, 1, device=self.device)
        self.actions = torch.zeros(*shape, 29, device=self.device)
        self.log_prob = torch.zeros(*shape, 1, device=self.device)
        self.dones = torch.zeros(*shape, 1, dtype=torch.bool, device=self.device)
        self.distribution_params = (torch.zeros_like(self.actions), torch.zeros_like(self.actions))
        self.index = 0

    def add(self, obs, actions, values, log_prob, params, components, dones):
        if self.index >= self.steps:
            raise RuntimeError('Rollout storage overflow')
        i = self.index
        self.observations[i] = obs
        for dst, src in ((self.actions, actions), (self.values, values), (self.log_prob, log_prob[:, None]),
                         (self.rewards, components), (self.dones, dones[:, None]),
                         *zip(self.distribution_params, params)):
            dst[i].copy_(src)
        self.index += 1

    def compute_returns(self, last_values):
        if self.index != self.steps:
            raise RuntimeError('Cannot compute returns from an incomplete rollout')
        self.returns[:], self.advantages[:] = gae(self.rewards, self.values, self.dones, last_values)

    def batches(self, num_mini_batches=4, epochs=5):
        size = self.steps*self.num_envs
        batch_size = size//num_mini_batches
        if batch_size < 1:
            raise ValueError('Rollout must contain at least one sample per minibatch')
        # Source draws one permutation and reuses it for every learning epoch.
        indices = torch.randperm(num_mini_batches*batch_size, device=self.device)
        flat = self.observations.flatten(0, 1)
        for _ in range(epochs):
            for i in range(num_mini_batches):
                ids = indices[i*batch_size:(i+1)*batch_size]
                yield SimpleNamespace(observations=flat[ids], actions=self.actions.flatten(0, 1)[ids],
                    values=self.values.flatten(0, 1)[ids], returns=self.returns.flatten(0, 1)[ids],
                    advantages=self.advantages.flatten(0, 1)[ids], old_log_prob=self.log_prob.flatten(0, 1)[ids],
                    old_params=tuple(v.flatten(0, 1)[ids] for v in self.distribution_params))

    def clear(self):
        self.index = 0
