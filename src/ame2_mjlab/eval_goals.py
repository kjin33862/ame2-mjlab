"""Eval-only goal filter: reject goal patches whose centre is in a hole or over void.

The inherited flat-patch sampler (``terrains/flat_patches.py``, from Isaac Lab) tests only a ring of
points around a candidate (radius 0.2-0.5 m) and stores the height of the last ring point, 0.2 m or
more from the centre. The centre itself is never tested, so a patch can sit with its centre in a
stones hole or over void while its ring lies on the surrounding surface.

Training is unchanged. The eval watcher computes :func:`patch_centre_ok` once for its board and
installs :func:`install_goal_filter` on the env's goal command: a goal is drawn exactly as the
source draws it (uniform over the patches in the 10 deg +x cone, else over all the tile's patches),
but only among patches whose centre passes. Drawing from the masked set is the same distribution
as rejecting a failed draw and resampling, and it uses one multinomial draw per env as before.
"""
from __future__ import annotations

import numpy as np
import torch

DROP = 0.05
"""m: a centre more than this below the lowest ring point is in a hole."""


def ring_offsets(radius):
    """The source's ring: 10 points (angles linspace(0, 2pi, 10)) per radius -> ``[K, 2]``."""
    radii = radius if isinstance(radius, (list, tuple)) else [radius]
    angle = np.linspace(0, 2*np.pi, 10)
    return np.concatenate([np.stack((r*np.cos(angle), r*np.sin(angle)), -1) for r in radii])


def patch_centre_ok(heights, patches_xy, radius, drop=DROP):
    """``heights(xy [..., 2]) -> z [...]`` (inf or NaN = no surface); ``patches_xy [P, 2]``.

    Returns ``[P]`` bool: the centre has a surface and is at most ``drop`` below the lowest ring
    point, plus ``centre_z [P]`` and ``ring_min [P]``."""
    xy = np.asarray(patches_xy, dtype=np.float64)
    ring = xy[:, None, :]+ring_offsets(radius)[None]
    centre_z = np.asarray(heights(xy), dtype=np.float64)
    ring_z = np.asarray(heights(ring), dtype=np.float64)
    ring_z = np.where(np.isfinite(ring_z), ring_z, np.nan)
    ring_min = np.nanmin(np.where(np.isnan(ring_z), np.inf, ring_z), axis=1)
    ok = np.isfinite(centre_z) & (centre_z >= ring_min-drop)
    return ok, centre_z, ring_min


def mujoco_heights(model, launch_z=20.):
    """Height function from downward rays on a MuJoCo model's static geometry. Movable bodies
    (the robot) are moved 1 km away first, so only the terrain is hit; a miss returns inf."""
    import mujoco
    data = mujoco.MjData(model)
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = model.jnt_qposadr[j]
            data.qpos[a:a+3] = [1000., 1000., -1000.]
    mujoco.mj_forward(model, data)
    gid = np.zeros(1, np.int32)
    down = np.array([0., 0., -1.])

    def heights(xy):
        xy = np.asarray(xy, dtype=np.float64)
        flat = xy.reshape(-1, 2)
        out = np.full(len(flat), np.inf)
        for i, (x, y) in enumerate(flat):
            d = mujoco.mj_ray(model, data, np.array([x, y, launch_z]), down, None, 1, -1, gid)
            if d >= 0:
                out[i] = launch_z-d
        return out.reshape(xy.shape[:-1])
    return heights


def board_mask(env, tiles, heights=None):
    """``[rows, cols, 30]`` bool mask of goal patches whose centre passes, for the board tiles
    ``tiles`` (``(family, name, row, col)``); every other tile stays all True. Also returns per
    tile ``(family, row, n_rejected, n_patches)``."""
    terrain = env.scene.terrain
    patches = terrain.flat_patches['target'].cpu().numpy()
    subs = terrain.cfg.source_cfg.sub_terrains
    heights = heights or mujoco_heights(env.sim.mj_model)
    mask = np.ones(patches.shape[:3], dtype=bool)
    report = []
    for fam, _, row, col in tiles:
        ok, _, _ = patch_centre_ok(heights, patches[row, col, :, :2], subs[fam].flat_patch_sampling['target'].patch_radius)
        mask[row, col] = ok
        report.append((fam, row, int((~ok).sum()), len(ok)))
    return torch.as_tensor(mask), report


def masked_patch_ids(patches, origins, cone_degrees, valid):
    """``sample_patch_ids`` (mdp/commands.py) restricted to ``valid [N, P]`` patches."""
    import math
    relative = patches[..., :2]-origins[:, None, :2]
    cone = relative[..., 1].abs() <= relative[..., 0]*math.tan(math.radians(cone_degrees))+.1
    mask = cone & valid
    mask = torch.where(mask.any(1, keepdim=True), mask, valid)
    mask = torch.where(mask.any(1, keepdim=True), mask, torch.ones_like(mask))
    return torch.multinomial(mask.float(), 1).squeeze(1)


def install_goal_filter(env, mask, term_name='base_pose'):
    """Replace the goal command's patch draw (this env instance only) by :func:`masked_patch_ids`."""
    import math
    term = env.command_manager.get_term(term_name)
    mask = mask.to(term.device)

    def _resample_command(env_ids):
        lv, ty = term.terrain.terrain_levels[env_ids], term.terrain.terrain_types[env_ids]
        p = term.valid_targets[lv, ty]
        ids = masked_patch_ids(p, term.terrain.env_origins[env_ids], term.cone_degrees, mask[lv, ty])
        term.target[env_ids] = p[torch.arange(len(env_ids), device=term.device), ids]
        term.target[env_ids, 2] += term.robot.cfg.init_state.pos[2]
        term.heading[env_ids] = torch.empty(len(env_ids), device=term.device).uniform_(-math.pi/3, math.pi/3)

    term._resample_command = _resample_command
    return term
