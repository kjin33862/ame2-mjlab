"""Read committed reference code without importing Isaac or touching its checkout."""
import ast
import os
from pathlib import Path
import subprocess

# Read-only reference checkouts (tests that need them are skipped when absent):
#   AME2_MINIMAL_DIR: ame2_minimal at 34b6fe9; ISAACLAB_DIR: IsaacLab at a859a5f.
# Default: sibling folders of this repository.
_ROOT = Path(__file__).resolve().parents[1]
A = Path(os.environ.get('AME2_MINIMAL_DIR', _ROOT.parent/'ame2_minimal')).expanduser()
I = Path(os.environ.get('ISAACLAB_DIR', _ROOT.parent/'IsaacLab')).expanduser()


def blob(repo, revision, path):
    return subprocess.check_output(['git', '-C', str(repo), 'show', revision+':'+path], text=True)


def source_terrains():
    from ame2_mjlab.terrains import geometry
    import numpy as np
    import trimesh
    # Independently execute the inherited helper implementations from I blobs.
    helper = dict(np=np, trimesh=trimesh)
    for path, names in [
        ('height_field/utils.py', ['height_field_to_mesh', 'convert_height_field_to_mesh']),
        ('trimesh/utils.py', ['make_border']),
    ]:
        text = blob(I, 'a859a5f', 'source/isaaclab/isaaclab/terrains/'+path)
        tree = ast.parse(text)
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        exec('from __future__ import annotations\nimport copy, functools\nfrom typing import Callable', helper)
        exec(compile(ast.Module(nodes, type_ignores=[]), '<Isaac inherited fixture>', 'exec'), helper)
    text = blob(A, '34b6fe9', 'ame2/ame2/tasks/custom_terrains.py')
    tree = ast.parse(text)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module.startswith('isaaclab'))]
    helper.update(SubTerrainBaseCfg=geometry.SubTerrainBaseCfg, HfTerrainBaseCfg=geometry.HfTerrainBaseCfg,
                  configclass=geometry.configclass)
    exec(compile(tree, '<AME-2 source geometry>', 'exec'), helper)
    text = blob(A, '34b6fe9', 'ame2/ame2/tasks/terrains.py')
    tree = ast.parse(text)
    tree.body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    helper.update(TerrainGeneratorCfg=geometry.TerrainGeneratorCfg, terrain_gen=geometry)
    exec(compile(tree, '<AME-2 source terrain configuration>', 'exec'), helper)
    return helper['AME2_TERRAINS_CFG_G1']


def source_flat_patches(raycaster, cfg, origin, seed):
    import numpy as np
    import torch
    import warp as wp
    text = blob(I, 'a859a5f', 'source/isaaclab/isaaclab/terrains/utils.py')
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'find_flat_patches')
    def raycast_mesh(starts, directions, mesh):
        hits = starts.clone()
        hits[:, 2] = torch.from_numpy(raycaster.heights(starts[:, :2].numpy()))
        return (hits, None, None, None)
    namespace = dict(np=np, torch=torch, wp=wp, raycast_mesh=raycast_mesh)
    exec(compile(ast.Module([node], type_ignores=[]), '<Isaac flat patch fixture>', 'exec'), namespace)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return namespace['find_flat_patches'](
            raycaster.mesh, cfg.num_patches, cfg.patch_radius, tuple(origin),
            cfg.x_range, cfg.y_range, cfg.z_range, cfg.max_height_diff).numpy()
