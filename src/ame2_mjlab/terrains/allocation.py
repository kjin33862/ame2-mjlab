# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Source 60-column curriculum allocation, independent of mjlab's allocator."""
from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
import trimesh

from .flat_patches import MeshRaycaster, find_flat_patches


@contextmanager
def numpy_seed(seed):
    """Source generators use the legacy NumPy stream; don't leak its state."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def column_families(cfg):
    names = tuple(cfg.sub_terrains)
    proportions = np.array([c.proportion for c in cfg.sub_terrains.values()])
    cumulative = np.cumsum(proportions/proportions.sum())
    return tuple(names[np.flatnonzero(i/cfg.num_cols+.001 < cumulative)[0]] for i in range(cfg.num_cols))


def environment_columns(num_envs, num_cols=60, device='cpu'):
    return torch.div(torch.arange(num_envs, device=device), num_envs/num_cols, rounding_mode='floor').long()


@dataclass
class Tile:
    meshes: list
    origin: np.ndarray
    target_patches: np.ndarray
    difficulty: float
    family: str
    row: int
    column: int


def generate_tile(cfg, family, difficulty, seed, row=0, column=0, *, sample_patches=True):
    """Keep independent source pieces and the source returned spawn origin."""
    sub = deepcopy(cfg.sub_terrains[family])
    with numpy_seed(seed):
        meshes, origin = sub.function(difficulty, sub)
    # Source centers each tile before its row/column translation, then centers
    # the entire board. Apply the equivalent combined translation once.
    offset = np.array([row*cfg.size[0]-cfg.num_rows*cfg.size[0]/2,
                       column*cfg.size[1]-cfg.num_cols*cfg.size[1]/2, 0.])
    origin = np.asarray(origin).copy()
    patches = np.empty((0, 3), dtype=np.float32)
    if sample_patches:
        # Isaac samples on the centered local mesh, before world translation.
        # Sampling at board coordinates would introduce column-dependent fp32
        # rounding into rejection at edges and narrow holes.
        centered = trimesh.util.concatenate(meshes)
        center = np.array([cfg.size[0]/2, cfg.size[1]/2, 0.])
        centered.apply_translation(-center)
        raycaster = MeshRaycaster(centered)
        local = find_flat_patches(raycaster, sub.flat_patch_sampling['target'], origin-center,
                                  generator=torch.Generator().manual_seed(seed))
        patches = local+origin+offset
    origin += offset
    for mesh in meshes:
        mesh.apply_translation(offset)
    return Tile(meshes, origin, patches, difficulty, family, row, column)


def tile_plan(cfg):
    """Iterate column then row, retaining all 600 independent realizations."""
    rng = np.random.default_rng(cfg.seed)
    for column, family in enumerate(column_families(cfg)):
        for row in range(cfg.num_rows):
            d = (row+rng.uniform())/cfg.num_rows
            low, high = cfg.difficulty_range
            yield row, column, family, low+(high-low)*d, int(rng.integers(0, 2**32-1))


def generate_board(cfg):
    for row, column, family, difficulty, seed in tile_plan(cfg):
        yield generate_tile(cfg, family, difficulty, seed, row, column)
