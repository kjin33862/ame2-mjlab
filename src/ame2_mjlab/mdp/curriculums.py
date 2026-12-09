# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Explicit schedule setters and final-episode terrain ladder."""
import math
import torch


def schedule(step, duration=24*2000):
    """Yaw / goal-cone / map-noise schedules over ``duration`` per-env steps (source: 24*2000; the
    runner sets env.ame2_schedule_steps from max_iterations, see resource_scaling)."""
    fraction = min(step/duration, 1.)
    return dict(yaw_limit=math.pi*fraction, cone_degrees=10.+35.*fraction, map_z_noise=.05*fraction)


class TerrainLadder:
    def __init__(self, num_envs, device='cpu'):
        self.success_ema = torch.zeros(num_envs, device=device)

    def ending_episode(self, env_ids, goal, time_left, levels, num_rows=10):
        # Caller supplies the ending goal before origin/command reset.
        d = goal[env_ids, :2].norm(dim=1)
        success = (d < .5) & (time_left[env_ids] < 4.)
        self.success_ema[env_ids] = .8*self.success_ema[env_ids]+.2*success.float()
        up = (d < .5) & (self.success_ema[env_ids] > .5)
        down = d > 4.
        new = levels[env_ids]+up.long()-down.long()
        levels[env_ids] = torch.where(new >= num_rows, torch.randint_like(new, num_rows), new.clamp_min(0))
        return up, down

    def family_metrics(self, levels, columns, column_names):
        result = {}
        for family in dict.fromkeys(column_names):
            family_cols = torch.tensor([i for i, n in enumerate(column_names) if n == family], device=columns.device)
            selected = torch.isin(columns, family_cols)
            if selected.any():
                result[f'Log/TerrainLevel/Terrain_{family}'] = levels[selected].float().mean().item()
                result[f'Log/SuccessRate/Terrain_{family}'] = self.success_ema[selected].mean().item()
        result['Log/SuccessRateReachEMA'] = self.success_ema.mean().item()
        return result


def terrain_curriculum(env, env_ids):
    """Called by mjlab before reset writes, command resampling and counter reset."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if not hasattr(env, 'ame2_ladder'):
        env.ame2_ladder = TerrainLadder(env.num_envs, env.device)
    terrain = env.scene.terrain
    goal = env.command_manager.get_command('base_pose').clone()
    time_left = (env.max_episode_length-env.episode_length_buf).clone()*env.step_dt
    env.ame2_ending_episode = dict(ids=env_ids.clone(), goal=goal[env_ids].clone(), time_left=time_left[env_ids].clone())
    env.ame2_ladder.ending_episode(env_ids, goal, time_left, terrain.terrain_levels, terrain.terrain_origins.shape[0])
    terrain.env_origins[env_ids] = terrain.terrain_origins[terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]]
    env.extras['log'].update(env.ame2_ladder.family_metrics(terrain.terrain_levels, terrain.terrain_types, terrain.column_names))
    if getattr(env.cfg, 'ame2_schedules', True):
        env.ame2_schedule = schedule(env.common_step_counter, getattr(env, 'ame2_schedule_steps', 24*2000))
        env.command_manager.get_term('base_pose').cone_degrees = env.ame2_schedule['cone_degrees']
        env.extras['log'].update({'Curriculum/YawLimit': env.ame2_schedule['yaw_limit'],
                                  'Curriculum/GoalConeAngle': env.ame2_schedule['cone_degrees'],
                                  'Curriculum/MapNoise': env.ame2_schedule['map_z_noise']})
    return terrain.terrain_levels.float().mean()
