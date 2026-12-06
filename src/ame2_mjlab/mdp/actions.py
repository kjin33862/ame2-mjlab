# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""AME-2 inclusive per-env delay, advanced at every physics apply call."""
from dataclasses import dataclass
import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg


class SubstepDelay:
    def __init__(self, processed, delay_range=(0, 1)):
        self.delay_range = delay_range
        self.history = processed[:, None].repeat(1, delay_range[1]+1, 1)
        self.steps = torch.zeros(len(processed), dtype=torch.long, device=processed.device)

    def reset(self, processed, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.steps[ids] = torch.randint(*[self.delay_range[0], self.delay_range[1]+1],
                                       self.steps[ids].shape, device=self.steps.device)
        self.history[ids] = processed[ids, None].expand(-1, self.history.shape[1], -1)

    def apply(self, processed):
        self.history = torch.roll(self.history, shifts=1, dims=1)
        self.history[:, 0] = processed
        return self.history[torch.arange(len(processed), device=processed.device), self.steps]


class DelayedJointPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        assert self.action_dim == 29
        self.delay = SubstepDelay(self._processed_actions, cfg.delay_range)

    def process_actions(self, actions):
        # M's cfg.clip clips processed targets. The AME raw clip must precede
        # the per-joint scale and default pose; keep cfg.clip unset.
        super().process_actions(actions.clamp(-100., 100.))

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.delay.reset(self._processed_actions, env_ids)

    def apply_actions(self):
        target = self.delay.apply(self._processed_actions)
        self._entity.set_joint_position_target(target, joint_ids=self._target_ids)


@dataclass(kw_only=True)
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    delay_range: tuple[int, int] = (0, 1)

    def build(self, env):
        if self.clip is not None:
            raise ValueError('AME raw clipping is before scaling; processed target clipping is disabled')
        return DelayedJointPositionAction(self, env)
