# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Teacher groups with source ordering and no empirical normalization."""
import torch
from ame2_mjlab.sensors.height_scan import scan_heights


def goal_observation(command, dist_thr=None):
    xy, yaw = command[:, :2], command[:, 3]
    if dist_thr is not None:
        distance = xy.norm(dim=1)
        far = distance > dist_thr
        xy = torch.where(far[:, None], xy*(dist_thr/distance.clamp_min(1e-6))[:, None], xy)
        random_yaw = torch.rand_like(yaw)*2*torch.pi-torch.pi
        yaw = torch.where(far, random_yaw, yaw)
    return torch.cat((xy, yaw.sin()[:, None], yaw.cos()[:, None]), -1)


def proprioception(s, corruption=True):
    terms = [s.root_velocity_b, s.root_ang_velocity_b, s.gravity, s.q-s.default_q, s.qd-s.default_qd]
    widths = [.1, .2, .05, .01, 1.5]
    if corruption:
        terms = [value+(torch.rand_like(value)*2-1)*width for value, width in zip(terms, widths)]
    out = torch.cat((*terms, s.prev_action.clamp(-50, 50), goal_observation(s.goal, 2.)), -1)
    assert out.shape[-1] == 100
    return out


def critic_observation(s, scan_reference_z):
    ids = s.layout.body_ids(s.layout.contact_names)
    bits = (s.contacts[:, :, ids].norm(dim=-1).amax(1) > 1.).float()
    heights = scan_heights(s.raw_heights, scan_reference_z, bias_range=(-10., -10.))
    out = torch.cat((s.root_velocity_b, s.root_ang_velocity_b, s.gravity,
                     s.q-s.default_q, s.qd-s.default_qd, s.prev_action.clamp(-50, 50),
                     goal_observation(s.goal), (1-s.steps/s.max_steps)[:, None], bits, heights), -1)
    assert out.shape[-1] == s.layout.critic_dim
    return out


def teacher_prop(env):
    env.ame2_begin_observations()
    return proprioception(env.ame2_state(), env.cfg.ame2_corruption)


def teacher_mapping(env):
    from ame2_mjlab.sensors.height_scan import mapping_from_sensor
    return mapping_from_sensor(env.scene['height_scanner'], (.001, .001, env.ame2_schedule['map_z_noise']))


def critic(env):
    sensor = env.scene['height_scanner_critic']
    return critic_observation(env.ame2_state(), sensor.data.pos_w[:, 2])
