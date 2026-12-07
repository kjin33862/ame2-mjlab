"""Local terrain importer retaining the source board and allocation semantics."""
from dataclasses import dataclass
from copy import deepcopy
import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_entity import TerrainEntity, TerrainEntityCfg
from mjlab.scene.scene import Scene
from .allocation import column_families, environment_columns
from .collision import apply_tile_plan, add_mesh_geom
from .parallel import board_plans
from .geometry import make_border


@dataclass
class SourceTerrainCfg(TerrainEntityCfg):
    terrain_type: str = 'generator'
    source_cfg: object = None
    smoke_fixture: str | None = None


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
        # Tiles are built in parallel workers and applied in serial tile order.
        for row, column, origin, target_patches, plan in board_plans(cfg):
            if target_patches.shape != (30, 3) or not np.isfinite(target_patches).all():
                raise RuntimeError('Every active tile must supply 30 finite target patches')
            apply_tile_plan(self._spec, body, plan)
            origins[row, column] = origin
            patches[row, column] = target_patches
        for i, mesh in enumerate(make_border(
            (cfg.num_rows*12+2*cfg.border_width, cfg.num_cols*12+2*cfg.border_width),
            (cfg.num_rows*12, cfg.num_cols*12), 1., (0., 0., -.5))):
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
