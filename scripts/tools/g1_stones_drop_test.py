"""Full-G1 drop into stones gaps (MuJoCo-Warp kernels on the CPU device, raised contact cap).

One mjlab G1 per world, holding its default pose with its own actuators, is dropped into the
pits of the hardest stones tile at several positions (gap centres and stone edges), body
orientations (upright, lying, head first) and initial speeds, and simulated for 2 s.

Every 5 steps each robot body's link origin is compared with the native terrain surface:
the lowest surface within +-3 cm of the body's xy (ray-cast down on the terrain-only model).

  tunnelled       a body origin more than 5 cm below that surface
  below_bottom    a body origin below the solid bottom of the stones hfield (pit bottom - base)

The surface, pit depth and hfield samples are unchanged by --base; only the solid depth under
the pit bottom (the hfield base) varies.

  nice -n 10 .venv/bin/python scripts/tools/g1_stones_drop_test.py --base 0.1 --out OUT.json
"""
import argparse
from copy import deepcopy
import json
import time

import numpy as np

SPEEDS = (0., 3., 6.)          # initial downward speed, m/s (plus 1 m/s horizontal)
POSES = ('upright', 'lying', 'head_first')
TOL = .05


def stones_tile(base):
    from ame2_mjlab.terrains import native
    from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1
    from ame2_mjlab.terrains.allocation import tile_plan
    native.STONES_BASE = base
    cfg = deepcopy(AME2_TERRAINS_CFG_G1)
    r, c, f, d, s = max((p for p in tile_plan(cfg) if p[2] == 'stones'), key=lambda p: p[3])
    tile, geoms = native.native_from_plan(cfg, f, d, s, r, c, pitch=.05, stones='hfield', stones_pitch=.025)
    h = next(g for g in geoms if g.source == 'stones_hfield')
    return geoms, h, dict(row=r, column=c, difficulty=float(d))


def gap_sites(h, n_centre=3, n_edge=3, seed=0):
    """Gap cells (pit level) by distance to the nearest stone cell."""
    from scipy.ndimage import distance_transform_edt
    Z = h.data[::-1].T                      # back to (i along x, j along y)
    pit = Z <= 1e-6
    dist = distance_transform_edt(pit)*h.pitch
    nx, ny = Z.shape
    X = h.pos[0]-h.size[0]+np.arange(nx)*h.pitch
    Y = h.pos[1]-h.size[1]+np.arange(ny)*h.pitch
    inner = np.zeros_like(pit); inner[40:-40, 40:-40] = True   # keep 1 m off the tile edge
    rng = np.random.default_rng(seed)
    sites = []
    centre = np.argwhere(pit & inner & (dist >= np.percentile(dist[pit & inner], 90)))
    edge = np.argwhere(pit & inner & (dist > .03) & (dist <= .08))
    for kind, cand, k in (('centre', centre, n_centre), ('edge', edge, n_edge)):
        for i, j in cand[rng.choice(len(cand), k, replace=False)]:
            sites.append(dict(kind=kind, x=float(X[i]+.0013), y=float(Y[j]+.0017), gap_halfwidth=float(dist[i, j])))
    return sites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=float, required=True)
    ap.add_argument('--cap', type=int, default=None)
    ap.add_argument('--seconds', type=float, default=2.)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    import mujoco
    import warp as wp
    from ame2_mjlab.hfield_contacts import apply_hfield_contact_cap, HFIELD_MAX_CONTACTS
    cap = apply_hfield_contact_cap(args.cap or HFIELD_MAX_CONTACTS)
    import mujoco_warp as mjwarp
    from ame2_mjlab.terrains.native import tile_spec, STONE_PIT_DEPTH
    import importlib.util, pathlib
    spec_ts = importlib.util.spec_from_file_location('ts', pathlib.Path(__file__).with_name('terrain_sample.py'))
    ts = importlib.util.module_from_spec(spec_ts); spec_ts.loader.exec_module(ts)

    geoms, h, tile_info = stones_tile(args.base)
    pit_bottom = float(h.pos[2]); solid_bottom = pit_bottom-args.base
    lowest_top = pit_bottom+STONE_PIT_DEPTH
    sites = gap_sites(h)

    # terrain-only model for surface rays
    tspec = mujoco.MjSpec()
    tspec.worldbody.add_body(name='terrain')
    tspec.attach(tile_spec(geoms), prefix='t_', frame=tspec.worldbody.add_frame())
    tm = tspec.compile(); td = mujoco.MjData(tm); mujoco.mj_forward(tm, td)
    gid = np.zeros(1, np.int32); down = np.array([0., 0., -1.])

    def surface_min(x, y):
        best = np.inf
        for dx in (-.03, 0., .03):
            for dy in (-.03, 0., .03):
                dist = mujoco.mj_ray(tm, td, np.array([x+dx, y+dy, 60.]), down, None, 1, -1, gid)
                if dist >= 0:
                    best = min(best, 60.-dist)
        return best

    # one robot on the stones tile
    spec = mujoco.MjSpec.from_string(ts.terrain_document([([], [])]))
    tb = spec.body('terrain')
    spec.attach(tile_spec(geoms), prefix='t_', frame=tb.add_frame())
    joints, ctrl = ts.default_pose()
    spec.attach(ts.robot_spec(), prefix='g1/', frame=spec.worldbody.add_frame())
    m = spec.compile()
    pelvis = m.body('g1/pelvis').id
    robot_bodies = np.array([b for b in range(m.nbody) if m.body_rootid[b] == pelvis])
    terrain_body = m.body('terrain').id

    for site in sites:
        ring = [(site['x']+r*np.cos(a), site['y']+r*np.sin(a)) for r in (0., .25, .5, .7)
                for a in np.linspace(0, 2*np.pi, 16, endpoint=False)]
        tops = [60.-mujoco.mj_ray(tm, td, np.array([x, y, 60.]), down, None, 1, -1, gid) for x, y in ring]
        site['spawn_ground'] = float(max(tops))
        site['drop_to_pit_m'] = float(max(tops)-pit_bottom)
    cases, qpos0, qvel0 = [], [], []
    rng = np.random.default_rng(1)
    for site in sites:
        for pose in POSES:
            for v in SPEEDS:
                quat = np.zeros(4)
                euler = dict(upright=(0, 0, 0), lying=(0, 90, 0), head_first=(0, 180, 0))[pose]
                mujoco.mju_euler2Quat(quat, np.radians(euler), 'xyz')
                # lowest body 0.1 m above the highest surface within 0.7 m; pelvis offset by pose
                z = site['spawn_ground']+.1+dict(upright=.8, lying=.25, head_first=.9)[pose]
                q = np.concatenate([[site['x'], site['y'], z], quat, joints])
                a = rng.uniform(0, 2*np.pi)
                qd = np.zeros(m.nv); qd[:3] = [np.cos(a), np.sin(a), -v]
                cases.append(dict(site=site, pose=pose, speed=v)); qpos0.append(q); qvel0.append(qd)
    nworld = len(cases)
    mjd = mujoco.MjData(m)
    t0 = time.time()
    with wp.ScopedDevice('cpu'):
        wm = mjwarp.put_model(m)
        d = mjwarp.put_data(m, mjd, nworld=nworld, nconmax=512*nworld, njmax=4096*nworld)
        d.qpos.assign(np.array(qpos0, dtype=np.float32))
        d.qvel.assign(np.array(qvel0, dtype=np.float32))
        d.ctrl.assign(np.tile(ctrl, (nworld, 1)).astype(np.float32))
        mjwarp.forward(wm, d)
        tunnel = np.zeros(nworld, bool); below = np.zeros(nworld, bool)
        worst = np.full(nworld, -np.inf); worst_body = [''] * nworld
        limit_viol = np.zeros(nworld); nan = np.zeros(nworld, bool)
        jnt = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]]
        jadr = m.jnt_qposadr[jnt]; lo, hi = m.jnt_range[jnt].T
        for step in range(int(args.seconds/m.opt.timestep)):
            mjwarp.step(wm, d)
            if step % 5 == 4:
                q = d.qpos.numpy(); xpos = d.xpos.numpy()
                nan |= ~np.isfinite(q).all(1)
                jq = q[:, jadr]
                limit_viol = np.maximum(limit_viol, np.maximum(jq-hi, lo-jq).max(1))
                for w in range(nworld):
                    if nan[w]:
                        continue
                    for b in robot_bodies:
                        x, y, z = xpos[w, b]
                        if z < solid_bottom-TOL:
                            below[w] = True
                        s = surface_min(x, y)
                        if np.isfinite(s) and s-z > worst[w]:
                            worst[w] = s-z; worst_body[w] = m.body(b).name
                        if np.isfinite(s) and z < s-TOL:
                            tunnel[w] = True
    for k, c in enumerate(cases):
        c.update(tunnelled=bool(tunnel[k]), below_bottom=bool(below[k]), nan=bool(nan[k]),
                 deepest_below_surface_m=float(worst[k]), deepest_body=worst_body[k],
                 max_joint_limit_violation_rad=float(limit_viol[k]))
    out = dict(base=args.base, cap=cap, tile=tile_info, pit_bottom=pit_bottom, solid_bottom=solid_bottom,
               lowest_stone_top=lowest_top, seconds=args.seconds, worlds=nworld, wall_s=time.time()-t0,
               tunnelled=int(tunnel.sum()), below_bottom=int(below.sum()), nan=int(nan.sum()), cases=cases)
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
    print('RESULT', json.dumps({k: v for k, v in out.items() if k != 'cases'}), flush=True)


if __name__ == '__main__':
    main()
