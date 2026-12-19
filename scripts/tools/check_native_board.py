"""Full-board checks of the native terrain using the backend's GPU BVH rays.

1. Target patches: every tile's 30 source patches re-validated on the NATIVE surface
   with the source rule (10-point ring at the family patch radius, all hits finite,
   max - min <= family max_height_diff), plus |native height - patch z|.
2. Seams: rays exactly on every internal tile seam must hit wherever rays 1 mm to
   either side hit.
3. Native vs source height error per family: random points per tile, source heights
   from the source meshes (CPU, niced workers), native heights from GPU rays.

  .venv/bin/python scripts/tools/check_native_board.py [--hfield-pitch P] [--stones mesh|box]

Writes logs/stage8/native_board_check<tag>.json (ignored).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np


def source_points(args):
    cfg, (row, column, family, difficulty, seed), n = args
    import trimesh
    from ame2_mjlab.terrains.allocation import generate_tile
    from ame2_mjlab.terrains.flat_patches import MeshRaycaster
    tile = generate_tile(cfg, family, difficulty, seed, row, column, sample_patches=False)
    offset = np.array([row*cfg.size[0]-cfg.num_rows*cfg.size[0]/2, column*cfg.size[1]-cfg.num_cols*cfg.size[1]/2])
    rng = np.random.default_rng(row*1000+column)
    xy = offset+rng.uniform(.02, 11.98, (n, 2))
    hs = MeshRaycaster(trimesh.util.concatenate(tile.meshes)).heights(xy).astype(float)
    return row, column, family, xy, hs


def _init():
    import os
    os.nice(10)
    import torch
    torch.set_num_threads(1)


class GpuRays:
    def __init__(self, mjm):
        import mujoco
        import warp as wp
        import mujoco_warp as mjwarp
        self.wp, self.mjwarp = wp, mjwarp
        mjd = mujoco.MjData(mjm); mujoco.mj_forward(mjm, mjd)
        with wp.ScopedDevice('cuda:0'):
            self.m = mjwarp.put_model(mjm)
            self.d = mjwarp.put_data(mjm, mjd, nworld=1)
            self.rc = mjwarp.create_render_context(
                mjm, nworld=1, cam_res=[], render_rgb=[], render_depth=[], render_seg=[], use_textures=False,
                use_shadows=False, enabled_geom_groups=[0], cam_active=[])
            mjwarp.refit_bvh(self.m, self.d, self.rc)

    def heights(self, xy, z0=60., chunk=1 << 20):
        wp, mjwarp = self.wp, self.mjwarp
        out = np.empty(len(xy))
        with wp.ScopedDevice('cuda:0'):
            for s in range(0, len(xy), chunk):
                p = xy[s:s+chunk]; n = len(p)
                pnt = wp.array(np.c_[p, np.full(n, z0)][None].astype(np.float32), dtype=wp.vec3)
                vec = wp.array(np.tile(np.float32([0, 0, -1]), (1, n, 1)), dtype=wp.vec3)
                dist = wp.zeros((1, n), dtype=float); gid = wp.zeros((1, n), dtype=int)
                nrm = wp.zeros((1, n), dtype=wp.vec3)
                mjwarp.rays(self.m, self.d, pnt, vec, mjwarp._src.types.vec6(1, 0, 0, 0, 0, 0), True,
                            wp.array(np.full(n, -1), dtype=int), dist, gid, nrm, self.rc)
                wp.synchronize()
                dd = dist.numpy()[0]
                out[s:s+n] = np.where(dd >= 0, z0-dd, np.inf)
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--hfield-pitch', type=float, default=None)
    p.add_argument('--stones', choices=('mesh', 'box', 'hfield'), default=None)
    p.add_argument('--points-per-tile', type=int, default=20000)
    p.add_argument('--tag', default='')
    args = p.parse_args()
    from ame2_mjlab.cli import configure_cache
    configure_cache()
    from ame2_mjlab.terrains.allocation import tile_plan
    from ame2_mjlab.terrains.entity import SourceTerrain
    from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
    tcfg = make_env_cfg('lab').scene.terrain
    if args.hfield_pitch is not None:
        tcfg.hfield_pitch = args.hfield_pitch
    if args.stones is not None:
        tcfg.stones = args.stones
    tcfg.num_envs = 1
    t = time.perf_counter()
    terrain = SourceTerrain(tcfg, device='cpu')
    mjm = terrain.spec.compile()
    out = dict(terrain=dict(collision=tcfg.collision, hfield_pitch=tcfg.hfield_pitch, stones=tcfg.stones),
               build_and_compile_s=time.perf_counter()-t, ngeom=int(mjm.ngeom), nhfield=int(mjm.nhfield),
               nmesh=int(mjm.nmesh), nflex=int(mjm.nflex), counts=terrain.native_counts)
    rays = GpuRays(mjm)
    cfg = deepcopy(tcfg.source_cfg)
    families = terrain.column_names

    # 1. target patches on the native surface
    patches = terrain._flat_patches['target'].numpy()        # [rows, cols, 30, 3] world
    angle = np.linspace(0, 2*np.pi, 10, dtype=np.float32)
    bad, worst_z, worst_diff = [], 0., {}
    per_family_margin = {}
    for col, fam in enumerate(families):
        pc = cfg.sub_terrains[fam].flat_patch_sampling['target']
        ring = np.stack([pc.patch_radius*np.cos(angle), pc.patch_radius*np.sin(angle)], -1)
        P = patches[:, col]                                     # [rows, 30, 3]
        xy = (P[..., None, :2]+ring).reshape(-1, 2)
        h = rays.heights(xy).reshape(cfg.num_rows, 30, 10)
        spread = h.max(-1)-h.min(-1)
        ok = np.isfinite(h).all(-1) & (spread <= pc.max_height_diff+1e-6)
        dz = np.abs(h[..., -1]-P[..., 2])
        worst_z = max(worst_z, float(np.nanmax(np.where(np.isfinite(dz), dz, np.nan))))
        fam_worst = per_family_margin.setdefault(fam, dict(max_spread=0., limit=pc.max_height_diff, max_dz=0., invalid=0))
        fam_worst['max_spread'] = max(fam_worst['max_spread'], float(np.where(np.isfinite(spread), spread, np.inf).max()))
        fam_worst['max_dz'] = max(fam_worst['max_dz'], float(np.where(np.isfinite(dz), dz, np.inf).max()))
        fam_worst['invalid'] += int((~ok).sum())
        for r, k in zip(*np.nonzero(~ok)):
            bad.append(dict(row=int(r), col=col, family=fam, patch=int(k), spread=float(spread[r, k]),
                            finite=bool(np.isfinite(h[r, k]).all()), xyz=P[r, k].tolist(), ring_native=h[r, k].tolist()))
    out['patches'] = dict(total=int(patches.shape[0]*patches.shape[1]*30), invalid=len(bad), max_abs_dz=worst_z,
                          per_family=per_family_margin, invalid_patches=bad)

    # 2. seams
    rng = np.random.default_rng(0)
    seams = []
    hx, hy = cfg.num_rows*cfg.size[0]/2, cfg.num_cols*cfg.size[1]/2
    for r in range(1, cfg.num_rows):
        x = r*cfg.size[0]-hx
        y = rng.uniform(-hy+.01, hy-.01, 20000)
        seams.append(np.stack([np.full_like(y, x), y], 1))
    for c in range(1, cfg.num_cols):
        y = c*cfg.size[1]-hy
        x = rng.uniform(-hx+.01, hx-.01, 2000)
        seams.append(np.stack([x, np.full_like(x, y)], 1))
    S = np.concatenate(seams)
    on = rays.heights(S)
    along_x = np.isclose(np.mod(S[:, 0]+hx, cfg.size[0]), 0)
    d = np.where(along_x[:, None], [[1e-3, 0]], [[0, 1e-3]])
    side_a, side_b = rays.heights(S+d), rays.heights(S-d)
    expect = np.isfinite(side_a) | np.isfinite(side_b)
    out['seams'] = dict(points=len(S), misses_where_neighbour_hits=int((expect & ~np.isfinite(on)).sum()))

    # 3. native vs source height error per family
    jobs = [(cfg, e, args.points_per_tile) for e in tile_plan(cfg)]
    stats, all_err = {}, {}
    with ProcessPoolExecutor(16, mp_context=multiprocessing.get_context('spawn'), initializer=_init) as pool:
        for row, col, fam, xy, hs in pool.map(source_points, jobs, chunksize=2):
            hn = rays.heights(xy)
            both = np.isfinite(hs) & np.isfinite(hn)
            err = np.abs(hn-hs)[both]
            s = stats.setdefault(fam, dict(tiles=0, points=0, max=0., mismatch=0, over_2cm=0))
            s['tiles'] += 1; s['points'] += len(xy); s['max'] = max(s['max'], float(err.max()) if len(err) else 0.)
            s['mismatch'] += int((np.isfinite(hs) != np.isfinite(hn)).sum()); s['over_2cm'] += int((err > .02).sum())
            all_err.setdefault(fam, []).append(err)
    for fam, s in stats.items():
        e = np.concatenate(all_err[fam])
        s.update(mean=float(e.mean()), p99=float(np.percentile(e, 99)), p999=float(np.percentile(e, 99.9)),
                 over_2cm_pct=100*s.pop('over_2cm')/len(e), mismatch_pct=100*s['mismatch']/s['points'])
    out['height_error'] = stats
    path = Path('logs/stage8')/f'native_board_check{args.tag}.json'
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'height_error'}, indent=1))
    print('family | tiles | max | mean | p99 | p99.9 | >2cm % | hit mismatch %')
    for fam in families[::1]:
        if fam in stats:
            s = stats.pop(fam)
            print(f"{fam} | {s['tiles']} | {s['max']:.3f} | {s['mean']:.4f} | {s['p99']:.3f} | {s['p999']:.3f} | "
                  f"{s['over_2cm_pct']:.2f} | {s['mismatch_pct']:.3f}")


if __name__ == '__main__':
    main()
