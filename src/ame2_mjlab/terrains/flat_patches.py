# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Mesh ray rejection sampler adapted from Isaac Lab terrains/utils.py.

Uses a CPU Warp BVH, including for holes and nonconvex perturbed tops. Returned
patches are relative to the terrain's returned origin, as in the source.
"""
from __future__ import annotations

import numpy as np
import torch
import warp as wp


@wp.kernel
def _cast_down(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), hits: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, points[i], wp.vec3(0.0, 0.0, -1.0), 1.e6)
    z = wp.float32(wp.inf)
    if q.result:
        z = points[i][2] - q.t
    hits[i] = z


class MeshRaycaster:
    def __init__(self, mesh):
        self.bounds = mesh.bounds.copy()
        self.mesh = wp.Mesh(
            points=wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device='cpu'),
            indices=wp.array(np.asarray(mesh.faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device='cpu'),
        )

    def heights(self, xy, launch_z=100.):
        xy = np.asarray(xy, dtype=np.float32)
        points = np.empty((*xy.shape[:-1], 3), dtype=np.float32)
        points[..., :2] = xy
        points[..., 2] = launch_z
        starts = wp.array(points.reshape(-1, 3), dtype=wp.vec3, device='cpu')
        hits = wp.empty(len(starts), dtype=wp.float32, device='cpu')
        wp.launch(_cast_down, dim=len(starts), inputs=[self.mesh.id, starts, hits], device='cpu')
        return hits.numpy().reshape(xy.shape[:-1])


def find_flat_patches(raycaster, cfg, origin, *, generator=None):
    """Preserve ring geometry, retry order and Torch uniform sampling on CPU."""
    origin = torch.as_tensor(np.asarray(origin), dtype=torch.float32)
    xr = (max(cfg.x_range[0]+origin[0].item(), raycaster.bounds[0, 0]),
          min(cfg.x_range[1]+origin[0].item(), raycaster.bounds[1, 0]))
    yr = (max(cfg.y_range[0]+origin[1].item(), raycaster.bounds[0, 1]),
          min(cfg.y_range[1]+origin[1].item(), raycaster.bounds[1, 1]))
    zr = (cfg.z_range[0]+origin[2].item(), cfg.z_range[1]+origin[2].item())
    radii = cfg.patch_radius if isinstance(cfg.patch_radius, list) else [cfg.patch_radius]
    angle = torch.linspace(0, 2*np.pi, 10)
    ring = torch.cat([torch.stack((r*angle.cos(), r*angle.sin()), -1) for r in radii])
    ids = torch.arange(cfg.num_patches)
    patches = torch.zeros(cfg.num_patches, 3)
    for _ in range(10000):
        patches[ids, 0] = torch.empty(len(ids)).uniform_(*xr, generator=generator)
        patches[ids, 1] = torch.empty(len(ids)).uniform_(*yr, generator=generator)
        xy = patches[ids, None, :2] + ring[None]
        h = torch.from_numpy(raycaster.heights(xy.numpy()))
        patches[ids, 2] = h[:, -1]
        invalid = ((h < zr[0]) | (h > zr[1])).any(1) | ((h.max(1).values-h.min(1).values) > cfg.max_height_diff)
        ids = ids[invalid]
        if not len(ids):
            return (patches-origin).numpy()
    raise RuntimeError(f'Failed to find valid patches after 10000 retries: {len(ids)} invalid')
