# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Local configuration types and inherited border geometry (no Isaac runtime)."""
from dataclasses import dataclass, field
from copy import deepcopy
from typing import Callable
import trimesh


def configclass(cls):
    for name in cls.__dict__.get("__annotations__", {}):
        value = cls.__dict__.get(name)
        if isinstance(value, (list, dict, set)) or hasattr(value, "__dataclass_fields__"):
            setattr(cls, name, field(default_factory=lambda v=value: deepcopy(v)))
    return dataclass(cls, kw_only=True)


@dataclass(kw_only=True)
class FlatPatchSamplingCfg:
    num_patches: int = 10
    patch_radius: float | list[float] = .5
    max_height_diff: float = .05
    x_range: tuple = (-1e6, 1e6)
    y_range: tuple = (-1e6, 1e6)
    z_range: tuple = (-1e6, 1e6)


@dataclass(kw_only=True)
class SubTerrainBaseCfg:
    function: Callable | None = None
    proportion: float = 1.
    size: tuple = (12., 12.)
    flat_patch_sampling: dict = field(default_factory=dict)


@dataclass(kw_only=True)
class HfTerrainBaseCfg(SubTerrainBaseCfg):
    border_width: float = 0.
    horizontal_scale: float = .1
    vertical_scale: float = .005
    slope_threshold: float = .75


@dataclass(kw_only=True)
class TerrainGeneratorCfg:
    size: tuple
    border_width: float
    num_rows: int
    num_cols: int
    horizontal_scale: float
    vertical_scale: float
    slope_threshold: float
    use_cache: bool
    sub_terrains: dict
    seed: int = 42
    difficulty_range: tuple = (0., 1.)

    def __post_init__(self):
        for cfg in self.sub_terrains.values():
            cfg.size = self.size
            if isinstance(cfg, HfTerrainBaseCfg):
                cfg.horizontal_scale = self.horizontal_scale
                cfg.vertical_scale = self.vertical_scale
                cfg.slope_threshold = self.slope_threshold


def make_border(
    size: tuple[float, float], inner_size: tuple[float, float], height: float, position: tuple[float, float, float]
) -> list[trimesh.Trimesh]:
    """Generate meshes for a rectangular border with a hole in the middle.

    .. code:: text

        +---------------------+
        |#####################|
        |##+---------------+##|
        |##|               |##|
        |##|               |##| length
        |##|               |##| (y-axis)
        |##|               |##|
        |##+---------------+##|
        |#####################|
        +---------------------+
              width (x-axis)

    Args:
        size: The length (along x) and width (along y) of the terrain (in m).
        inner_size: The inner length (along x) and width (along y) of the hole (in m).
        height: The height of the border (in m).
        position: The center of the border (in m).

    Returns:
        A list of trimesh.Trimesh objects that represent the border.
    """
    # compute thickness of the border
    thickness_x = (size[0] - inner_size[0]) / 2.0
    thickness_y = (size[1] - inner_size[1]) / 2.0
    # generate tri-meshes for the border
    # top/bottom border
    box_dims = (size[0], thickness_y, height)
    # -- top
    box_pos = (position[0], position[1] + inner_size[1] / 2.0 + thickness_y / 2.0, position[2])
    box_mesh_top = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
    # -- bottom
    box_pos = (position[0], position[1] - inner_size[1] / 2.0 - thickness_y / 2.0, position[2])
    box_mesh_bottom = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
    # left/right border
    box_dims = (thickness_x, inner_size[1], height)
    # -- left
    box_pos = (position[0] - inner_size[0] / 2.0 - thickness_x / 2.0, position[1], position[2])
    box_mesh_left = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
    # -- right
    box_pos = (position[0] + inner_size[0] / 2.0 + thickness_x / 2.0, position[1], position[2])
    box_mesh_right = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
    # return the tri-meshes
    return [box_mesh_left, box_mesh_right, box_mesh_top, box_mesh_bottom]
