# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Lazy body-link finite differences with source reset blanking/cadence."""
from dataclasses import dataclass
from types import SimpleNamespace
import torch
from mjlab.sensor.sensor import Sensor, SensorCfg


class FiniteDifferences:
    def __init__(self, position, velocity):
        self.previous_position = position.clone()
        self.previous_velocity = velocity.clone()
        self.elapsed = torch.zeros(len(position), device=position.device)
        self.blank = torch.zeros(len(position), dtype=torch.long, device=position.device)
        self.data = SimpleNamespace(vel_w=torch.zeros_like(position), acc_w=torch.zeros_like(position))

    def reset(self, position, velocity, ids=None):
        ids = slice(None) if ids is None else ids
        self.previous_position[ids] = position[ids]
        self.previous_velocity[ids] = velocity[ids]
        self.elapsed[ids] = 0.
        self.blank[ids] = 2

    def update(self, dt):
        self.elapsed += dt

    def read(self, position):
        ids = (self.elapsed > 1e-6).nonzero().flatten()
        dt = self.elapsed[ids, None, None]
        velocity = (position[ids]-self.previous_position[ids])/dt
        acceleration = (velocity-self.previous_velocity[ids])/dt
        self.data.vel_w[ids] = velocity
        self.data.acc_w[ids] = torch.where((self.blank[ids] > 0)[:, None, None], 0., acceleration)
        self.blank[ids] = (self.blank[ids]-1).clamp_min(0)
        self.previous_position[ids] = position[ids]
        self.previous_velocity[ids] = velocity
        self.elapsed[ids] = 0.
        return self.data


class BodyAccelerationSensor(Sensor):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def edit_spec(self, scene_spec, entities):
        self.asset = entities[self.cfg.entity_name]

    def initialize(self, mj_model, model, data, device):
        self.fd = FiniteDifferences(self.asset.data.body_link_pos_w, self.asset.data.body_com_lin_vel_w)

    def update(self, dt):
        super().update(dt)
        self.fd.update(dt)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.fd.reset(self.asset.data.body_link_pos_w, self.asset.data.body_com_lin_vel_w, env_ids)

    def _compute_data(self):
        return self.fd.read(self.asset.data.body_link_pos_w)


@dataclass
class BodyAccelerationSensorCfg(SensorCfg):
    entity_name: str = 'robot'

    def build(self):
        return BodyAccelerationSensor(self)
