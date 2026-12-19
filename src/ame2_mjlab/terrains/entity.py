"""Source board (allocation, origins, target patches) with native MuJoCo collision terrain.

The default ``collision="native"`` rebuilds every tile from its source meshes as boxes,
hfields and exact convex stone meshes (terrains/native.py; differences in docs/parity.md).
``collision="legacy"`` keeps the stage-7 mesh/flex importer for comparison only: it cannot
build the full board (see docs/dev_log/PROGRESS.md stage 8).
"""
from dataclasses import dataclass
from copy import deepcopy
import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_entity import TerrainEntity, TerrainEntityCfg
from mjlab.scene.scene import Scene
from .allocation import column_families, environment_columns
from .collision import apply_tile_plan, add_mesh_geom
from .parallel import board_plans, board_native
from .native import native_tile, tile_spec
from .geometry import make_border


@dataclass
class SourceTerrainCfg(TerrainEntityCfg):
    terrain_type: str = 'generator'
    source_cfg: object = None
    smoke_fixture: str | None = None
    collision: str = 'native'        # 'native' or 'legacy'
    hfield_pitch: float = .05        # native heightfield pitch for rough/boxes/obstacles (0.1 = source grid)
    stones: str = 'hfield'           # native stones: 'hfield' (default; see parity.md), exact 'mesh' or upright 'box'
    stones_pitch: float = .025       # pitch when stones = 'hfield'
    profile: str = 'exact'           # 'exact' or 'lite' (stones as shallow-pit hfields; docs/terrain_profiles.md)


class SourceTerrain(TerrainEntity):
    def _build_spec(self):
        self._spec = mujoco.MjSpec()
        body = self._spec.worldbody.add_body(name='terrain')
        cfg = deepcopy(self.cfg.source_cfg)
        if self.cfg.smoke_fixture:
            # Explicit test fixture, never the registered source/lab baseline.
            family = self.cfg.smoke_fixture
            sub = cfg.sub_terrains[family]
            sub.proportion = 1.
            cfg.sub_terrains = {family: sub}
            cfg.num_rows = cfg.num_cols = 1
            cfg.difficulty_range = (.55, .55)
        self.column_names = column_families(cfg)
        origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        patches = np.zeros((cfg.num_rows, cfg.num_cols, 30, 3))
        border = make_border((cfg.num_rows*12+2*cfg.border_width, cfg.num_cols*12+2*cfg.border_width),
                             (cfg.num_rows*12, cfg.num_cols*12), 1., (0., 0., -.5))
        # Tiles are built in parallel workers and applied in serial tile order.
        if self.cfg.collision == 'native':
            tiles = board_native(cfg, self.cfg.hfield_pitch, self.cfg.stones, self.cfg.stones_pitch,
                                 profile=self.cfg.profile)
        elif self.cfg.collision == 'legacy':
            tiles = board_plans(cfg)
        else:
            raise ValueError(self.cfg.collision)
        self.native_counts = {}
        # Native top surface of the whole board (diagnostics only: tunnelling detection).
        self.surface_pitch = None
        if self.cfg.collision == 'native':
            from .native import SURFACE_PITCH
            self.surface_pitch = SURFACE_PITCH
            self.surface_origin = (-cfg.num_rows*cfg.size[0]/2, -cfg.num_cols*cfg.size[1]/2)
            n = int(round(cfg.size[0]/SURFACE_PITCH)), int(round(cfg.size[1]/SURFACE_PITCH))
            self.surface_map = np.full((cfg.num_rows*n[0], cfg.num_cols*n[1]), np.nan, np.float32)
            self.underside_map = np.full_like(self.surface_map, np.nan)
        for row, column, origin, target_patches, plan, *surface in tiles:
            if surface:
                cells = np.s_[row*n[0]:(row+1)*n[0], column*n[1]:(column+1)*n[1]]
                self.surface_map[cells], self.underside_map[cells] = surface[0]
            if target_patches.shape != (30, 3) or not np.isfinite(target_patches).all():
                raise RuntimeError('Every active tile must supply 30 finite target patches')
            if self.cfg.collision == 'native':
                # One small child spec per tile keeps MjSpec assembly linear.
                self._spec.attach(tile_spec(plan), prefix=f'tile_{row}_{column}_', frame=body.add_frame())
                for g in plan:
                    key = f'{g.kind}:{g.source}'
                    self.native_counts[key] = self.native_counts.get(key, 0)+1
            else:
                apply_tile_plan(self._spec, body, plan)
            origins[row, column] = origin
            patches[row, column] = target_patches
        if self.cfg.collision == 'native':
            self._spec.attach(tile_spec(native_tile(border)), prefix='outer_border_', frame=body.add_frame())
        else:
            for i, mesh in enumerate(border):
                add_mesh_geom(self._spec, body, mesh, f'outer_border_{i}')
        self.terrain_origins = torch.tensor(origins, dtype=torch.float32, device=self._device)
        self.max_terrain_level = cfg.num_rows
        initial_max = min(5, cfg.num_rows-1)
        self.terrain_levels = torch.randint(0, initial_max+1, (self.cfg.num_envs,), device=self._device)
        self.terrain_types = environment_columns(self.cfg.num_envs, cfg.num_cols, self._device)
        self.env_origins = self.terrain_origins[self.terrain_levels, self.terrain_types].clone()
        self._flat_patches = {'target': torch.tensor(patches, dtype=torch.float32, device=self._device)}
        self._flat_patch_radii = {'target': .3}


class SourceScene(Scene):
    def _add_terrain(self):
        cfg = self._cfg.terrain
        if cfg is None:
            return
        cfg.num_envs = self._cfg.num_envs
        cfg.env_spacing = self._cfg.env_spacing
        terrain = SourceTerrain(cfg, device=self._device)
        self._terrain = terrain
        self._entities['terrain'] = terrain
        frame = self._spec.worldbody.add_frame()
        self._spec.attach(terrain.spec, prefix='', frame=frame)
