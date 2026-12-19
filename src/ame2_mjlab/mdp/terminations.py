# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Source gates and non-overlapping stagnation snapshots."""
import torch

TERMINATION_NAMES = ('time_out', 'early_gravity', 'early_hip_acc', 'early_illegal_contact', 'early_stagnation')


class Stagnation:
    def __init__(self, positions, steps, dt=.02):
        self.position = positions.clone()
        self.time = steps.clone()*dt

    def check(self, position, steps, goal_distance, dt=.02):
        time = steps*dt
        reset = steps <= 1
        self.position[reset] = position[reset]
        self.time[reset] = time[reset]
        check = time-self.time >= 5.
        stagnant = check & ((position-self.position).norm(dim=1) < .5) & (goal_distance > 1.)
        self.position[check] = position[check]
        self.time[check] = time[check]
        return stagnant


def termination_flags(s, stagnation):
    time = s.steps*s.dt
    bad_gravity = ((s.gravity[:, 0].abs() > .985) | (s.gravity[:, 1].abs() > .7)
                   | (s.gravity[:, 2] > 0.)) & (time >= .2)
    hips = s.layout.body_ids(('left_hip_pitch_link', 'right_hip_pitch_link'))
    feet = s.contacts[:, :, s.feet].norm(dim=-1).amax(1) > 1.
    hip = ((s.acceleration[:, hips, 2].abs() > 100.) & feet).any(1) & (time >= 1.)
    illegal_ids = s.layout.body_ids(('torso_link', 'pelvis'))
    illegal = (s.contacts[:, :, illegal_ids].norm(dim=-1).mean(1) > 400.).any(1) & (time >= 1.)
    stall = stagnation.check(s.root_position, s.steps, s.goal[:, :2].norm(dim=1), s.dt)
    return torch.stack((s.steps >= s.max_steps, bad_gravity, hip, illegal, stall), -1)


def termination(env, index):
    return env.ame2_termination_flags()[:, index]
