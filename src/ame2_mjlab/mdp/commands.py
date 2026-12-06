# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""AME-2 world +x cone sampling and inherited yaw-frame pose commands."""
from dataclasses import dataclass
import math
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat, wrap_to_pi


def sample_patch_ids(patches, origins, cone_degrees):
    relative = patches[..., :2]-origins[:, None, :2]
    mask = relative[..., 1].abs() <= relative[..., 0]*math.tan(math.radians(cone_degrees))+.1
    mask = torch.where(mask.any(1, keepdim=True), mask, torch.ones_like(mask))
    return torch.multinomial(mask.float(), 1).squeeze(1)


def relative_goal(target, heading, position, quaternion):
    xyz = quat_apply_inverse(yaw_quat(quaternion), target-position)
    yaw = yaw_quat(quaternion)
    return torch.cat((xyz, wrap_to_pi(heading-2*torch.atan2(yaw[:, 3], yaw[:, 0]))[:, None]), -1)


class GoalCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene['robot']
        self.terrain = env.scene.terrain
        patches = self.terrain.flat_patches
        if 'target' not in patches:
            raise RuntimeError('AME-2 requires terrain target patches; spawn fallback is forbidden')
        self.valid_targets = patches['target']
        self.target = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading = torch.zeros(self.num_envs, device=self.device)
        self._command = torch.zeros(self.num_envs, 4, device=self.device)
        self.metrics = {k: torch.zeros(self.num_envs, device=self.device) for k in ('error_pos_2d', 'error_heading')}
        self.cone_degrees = cfg.cone_degrees

    @property
    def command(self):
        return self._command

    def _resample_command(self, env_ids):
        p = self.valid_targets[self.terrain.terrain_levels[env_ids], self.terrain.terrain_types[env_ids]]
        ids = sample_patch_ids(p, self.terrain.env_origins[env_ids], self.cone_degrees)
        self.target[env_ids] = p[torch.arange(len(env_ids), device=self.device), ids]
        self.target[env_ids, 2] += self.robot.cfg.init_state.pos[2]
        self.heading[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(-math.pi/3, math.pi/3)

    def _update_command(self):
        self._command[:] = relative_goal(self.target, self.heading, self.robot.data.root_link_pos_w,
                                         self.robot.data.root_link_quat_w)

    def _update_metrics(self):
        self.metrics['error_pos_2d'] = (self.target[:, :2]-self.robot.data.root_link_pos_w[:, :2]).norm(dim=1)
        yaw = yaw_quat(self.robot.data.root_link_quat_w)
        self.metrics['error_heading'] = wrap_to_pi(self.heading-2*torch.atan2(yaw[:, 3], yaw[:, 0])).abs()


@dataclass(kw_only=True)
class GoalCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (16.01, 16.01)
    cone_degrees: float = 10.

    def build(self, env):
        return GoalCommand(self, env)
