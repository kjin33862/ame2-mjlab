# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""All 23 source reward rates, adapted from AME-2 tasks/mdp/rewards.py."""
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat, wrap_to_pi

REWARD_SPECS = (
    ('ame2_position_tracking', 100.), ('ame2_heading_tracking', 50.),
    ('ame2_move2goal', 5.), ('ame2_standatgoal', 5.), ('early_termination_penalty', -500.),
    ('undesired_spinning', -1.), ('undesired_leaping', -1.), ('undesired_non_foot_contacts', -1.),
    ('undesired_stumbling', -1.), ('undesired_slippage', -1.), ('undesired_self_col_knee', -1.),
    ('undesired_self_col_torso', -1.), ('undesired_self_col_ankle', -1.), ('base_roll_rate', -.1),
    ('joint_regularization', -.001), ('action_smoothness', -.01), ('link_contact_forces', -1e-5),
    ('body_lin_acc_l1', -.001), ('joint_pos_limits', -1000.), ('joint_vel_limits', -1.),
    ('joint_torque_limits', -1.), ('ame2_optional_uppershaping', -1.), ('ame2_optional_foot_shaping', -1.),
)
REWARD_NAMES = tuple(name for name, _ in REWARD_SPECS)
assert len(REWARD_NAMES) == 23


def reward_rates(s):
    d = s.goal[:, :2].norm(dim=1)
    h = s.goal[:, 3]
    force_norm = s.contacts.norm(dim=-1)
    history_max = force_norm.amax(dim=1)
    feet = s.feet
    torso = s.layout.body_names.index('torso_link')
    nonfoot = s.bodies('^(?!.*ankle|d435_link|mid360_link).*_link')
    links = s.bodies('^(?!d435_link|mid360_link).*_link')
    upper = s.joints('.*_(shoulder_(pitch|roll|yaw)|elbow)_joint')
    velocity = quat_apply_inverse(s.root_quat, s.body_velocity_w[:, torso])[:, :2]
    speed = velocity.norm(dim=1)
    cosine = (velocity*s.goal[:, :2]).sum(1)/(speed*d+1e-6)
    close = d < .5
    flat = (s.raw_heights.amax(1)-s.raw_heights.amin(1)) < .3
    missing_feet = 1-(history_max[:, feet] > 1.).float().mean(1)
    at_goal = close & (h.abs() < .5)
    torso_angular = quat_apply_inverse(s.body_quat[:, torso], s.body_ang_velocity_w[:, torso])
    hard = torch.as_tensor(s.layout.hard_limits, dtype=s.q.dtype, device=s.q.device)
    velocity_limits = torch.as_tensor(s.layout.velocity_limits, dtype=s.q.dtype, device=s.q.device)
    effort_limits = torch.as_tensor(s.layout.effort_limits, dtype=s.q.dtype, device=s.q.device)
    mass = torch.as_tensor(s.layout.masses[links] >= .1, dtype=s.q.dtype, device=s.q.device)
    foot_yaw = yaw_quat(s.body_quat[:, feet])
    torso_yaw = yaw_quat(s.body_quat[:, torso])
    yaw_error = wrap_to_pi(2*torch.atan2(foot_yaw[..., 3], foot_yaw[..., 0])
                          -2*torch.atan2(torso_yaw[:, 3], torso_yaw[:, 0])[:, None])
    values = [
        1/(1+(d/2).square())*(s.time_left < 4)/4,
        1/(1+h.square())*(s.time_left < 2)/2*close,
        (close | ((speed >= .3) & (speed <= 2.) & (cosine > .5))).float(),
        at_goal.float()*torch.exp(-(missing_feet+1-s.gravity[:, 2].square()
                                   +(s.q-s.default_q).abs().mean(1)+d)/4),
        s.early_terms.float().sum(1)*(~s.time_out).float(),
        (s.body_ang_velocity_w[:, torso, 2].abs() > 3.).float(),
        ((~(force_norm[:, :, feet] > 1.).any(2)).any(1) & flat & (s.steps*s.dt >= .2)).float(),
        (history_max[:, nonfoot] > 1.).float().sum(1)+s.first_contact[:, nonfoot].float().sum(1),
        (s.contacts[:, :, links, :2].norm(dim=-1).amax(1)
         > 1.1*s.contacts[:, :, links, 2].amax(1)+1.).float().sum(1),
        ((s.contact_time[:, links] > .025) & (s.body_velocity_w[:, links, :2].norm(dim=-1) > .3)).float().sum(1),
        *[(s.pair_sums[group].amax(1) > 1.).float() for group in ('knee', 'torso', 'ankle')],
        torso_angular[:, 0].square(),
        s.qd.square().sum(1)+.01*s.torque.square().sum(1)+.001*s.qdd.square().sum(1),
        (s.action-s.prev_action).square().sum(1),
        (force_norm[:, :, links].mean(1).clamp(max=800.)-400.).clamp_min(0).square().sum(1),
        (s.acceleration[:, links].norm(dim=-1)*mass).sum(1),
        ((s.q-.95*hard[:, 1]).clamp_min(0)+(.95*hard[:, 0]-s.q).clamp_min(0)).sum(1),
        (s.qd.abs()-.9*velocity_limits).clamp_min(0).sum(1),
        (s.torque.abs()-.8*effort_limits).clamp_min(0).sum(1),
        (s.q[:, upper]-s.default_q[:, upper]).square().sum(1)*torch.where(flat, 1., .1),
        yaw_error.square().sum(1)*(.1+.9*(s.root_velocity_b[:, 0].abs() > .3).float()),
    ]
    return torch.stack(values, -1)


def weighted_components(s):
    weights = s.q.new_tensor([w for _, w in REWARD_SPECS])
    return reward_rates(s)*weights*s.dt


def component_rate(env, index):
    return env.ame2_reward_rates()[:, index]
