# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Source ij ray association, body/drift height reference and missing-hit rules."""
from dataclasses import dataclass, field
import torch
from mjlab.sensor.raycast_sensor import GridPatternCfg, RayCastSensor, RayCastSensorCfg


def grid_coordinates(device='cpu'):
    x = torch.arange(-1., 1.+1e-5, .08, device=device)+.5
    y = torch.arange(-.56, .56+1e-5, .08, device=device)
    gx, gy = torch.meshgrid(x, y, indexing='ij')
    return torch.stack((gx, gy), -1)


@dataclass
class SourceGridPattern(GridPatternCfg):
    size: tuple[float, float] = (2., 1.12)
    resolution: float = .08

    def generate_rays(self, mj_model, device):
        xy = grid_coordinates(device).flatten(0, 1)
        offsets = torch.cat((xy, torch.full_like(xy[:, :1], 20.)), -1)
        directions = torch.zeros_like(offsets)
        directions[:, 2] = -1.
        return offsets, directions


class HeightScanSensor(RayCastSensor):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.drift = torch.zeros_like(self._pos_w)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.drift[ids] = torch.empty_like(self.drift[ids]).uniform_(*self.cfg.drift_range)

    def postprocess_rays(self):
        super().postprocess_rays()
        self._invalidate_cache()

    def prepare_rays(self):
        super().prepare_rays()
        # Source drift is world-frame translation, shared by ray starts and
        # the reported tracked-body reference (which excludes launch height).
        self._cached_world_origins += self.drift[:, None, :]
        self._cached_frame_pos += self.drift[:, None, :]
        import warp as wp
        wp.to_torch(self._ray_pnt).copy_(self._cached_world_origins)


def scan_heights(hit_z, reference_z, valid=None, *, bias_range=(-1.5, -.65), clip=True):
    z = hit_z-reference_z[:, None]+.74
    valid = torch.isfinite(z) if valid is None else valid & torch.isfinite(z)
    if not torch.all(valid):
        minimum = torch.where(valid, z, 1e6).amin(1, keepdim=True)
        minimum = torch.where(valid.any(1, keepdim=True), minimum, -10.)
        bias = torch.empty((len(z), 1), device=z.device).uniform_(*bias_range)
        z = torch.where(valid, z, minimum+bias)
    return z.clamp(-1.5, 1.5) if clip else z


def mapping_from_sensor(sensor, noise=(.001, .001, 0.)):
    data = sensor.data
    z = scan_heights(data.hit_pos_w[..., 2], data.pos_w[:, 2], data.distances >= 0)
    xy = grid_coordinates(z.device).reshape(1, 390, 2).expand(len(z), -1, -1)
    xyz = torch.cat((xy, z[..., None]), -1)
    if noise is not None:
        perturbation = torch.stack([(torch.rand_like(z)*2-1)*width for width in noise], -1)
        xyz = xyz+perturbation
    return xyz.reshape(-1, 26, 15, 3)


@dataclass
class HeightScanSensorCfg(RayCastSensorCfg):
    pattern: SourceGridPattern = field(default_factory=SourceGridPattern)
    ray_alignment: str = 'yaw'
    max_distance: float = 1e6
    include_geom_groups: tuple[int, ...] = (0,)
    drift_range: tuple[float, float] = (-.04, .04)

    def build(self):
        return HeightScanSensor(self)
