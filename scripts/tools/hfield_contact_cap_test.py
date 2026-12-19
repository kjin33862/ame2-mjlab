"""Lying-geom test for the geom-hfield contact cap (MuJoCo-Warp kernels, CPU device).

Every distinct G1 collision geom shape is dropped as a free body carrying the mass of its
G1 body (x2 for margin), lying horizontally at yaw 0/30/45 deg, from 0.3 m onto one terrain
type, and simulated for 1.5 s. Every 10 steps the terrain surface under the body's CURRENT
xy is ray-cast; penetration = surface - (centre - radius). Fall-through = penetration
> 3 cm or the body leaving the terrain (no surface under it below its start). Overflow warnings from the kernel are counted by the caller from this process's
stdout (`height field collision overflow`).

  stdbuf -oL .venv/bin/python scripts/tools/hfield_contact_cap_test.py CAP TERRAIN

TERRAIN: box, flat0.025, flat0.05, stones, rough, climb_cap
"""
from copy import deepcopy
import json
import sys

import numpy as np

YAWS = (0., 30., 45.)


def g1_shapes():
    import mujoco
    from mjlab.entity import Entity
    from ame2_mjlab.tasks.g1.robot import get_robot_cfg
    m = Entity(get_robot_cfg()).spec.compile()
    shapes = {}
    for i in range(m.ngeom):
        if m.geom_contype[i] or m.geom_conaffinity[i]:
            t = int(m.geom_type[i])
            key = (t, *np.round(m.geom_size[i], 4))
            shapes.setdefault(key, (m.geom(i).name, float(m.body_mass[m.geom_bodyid[i]])))
    return [(name, t, size, mass) for (t, *size), (name, mass) in shapes.items()]


def terrain_and_sites(kind):
    """(tile geoms, list of xy drop sites) for one terrain type."""
    from ame2_mjlab.terrains.native import NativeGeom, native_from_plan
    from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1
    from ame2_mjlab.terrains.allocation import tile_plan
    if kind == 'box':
        g = NativeGeom('box', np.array([0., 0., -.05]), np.eye(3), np.array([4., 4., .05]), 'box', True)
        xs = np.linspace(-3, 3, 6)
        return [g], [(x, y) for x in xs for y in xs]
    if kind.startswith('flatE'):
        # flat surface with a normal elevation range (data 0.5 of a 1 m range, surface at z = 0)
        pitch = float(kind[5:])
        n = int(round(8/pitch))+1
        g = NativeGeom('hfield', np.array([0., 0., -.5]), np.eye(3), np.array([4., 4., 1., .5]), 'hfield', True,
                       np.full((n, n), .5))
        xs = np.linspace(-3, 3, 6)
        return [g], [(x, y) for x in xs for y in xs]
    if kind.startswith('flat'):
        pitch = float(kind[4:])
        n = int(round(8/pitch))+1
        g = NativeGeom('hfield', np.zeros(3), np.eye(3), np.array([4., 4., 1e-4, .5]), 'hfield', True, np.zeros((n, n)))
        xs = np.linspace(-3, 3, 6)
        return [g], [(x, y) for x in xs for y in xs]
    cfg = deepcopy(AME2_TERRAINS_CFG_G1)
    family = {'stones': 'stones', 'rough': 'rough', 'climb_cap': 'climb_up'}[kind]
    r, c, f, d, s = max((p for p in tile_plan(cfg) if p[2] == family), key=lambda p: p[3])
    tile, geoms = native_from_plan(cfg, f, d, s, r, c, pitch=.05, stones='hfield', stones_pitch=.025)
    rng = np.random.default_rng(0)
    if kind == 'climb_cap':
        caps = [g for g in geoms if g.kind == 'hfield' and g.source == 'capped']
        sites = [tuple(g.pos[:2]+rng.uniform(-.3, .3, 2)) for g in caps for _ in range(8)]
    elif kind == 'stones':
        h = next(g for g in geoms if g.source == 'stones_hfield')
        sites = [tuple(h.pos[:2]+rng.uniform(-.8, .8, 2)*h.size[:2]) for _ in range(36)]
    else:
        h = next(g for g in geoms if g.kind == 'hfield')
        sites = [tuple(h.pos[:2]+rng.uniform(-.8, .8, 2)*h.size[:2]) for _ in range(36)]
    return geoms, sites


def main(cap, kind):
    import mujoco
    import warp as wp
    from ame2_mjlab.hfield_contacts import apply_hfield_contact_cap
    if cap > 0:
        apply_hfield_contact_cap(cap)
    import mujoco_warp as mjwarp
    from ame2_mjlab.terrains.native import tile_spec
    geoms, sites = terrain_and_sites(kind)
    shapes = g1_shapes()
    spec = mujoco.MjSpec()
    spec.option.timestep = .005
    tb = spec.worldbody.add_body(name='terrain')
    spec.attach(tile_spec(geoms), prefix='t_', frame=tb.add_frame())
    terrain_only = spec.compile()
    td = mujoco.MjData(terrain_only); mujoco.mj_forward(terrain_only, td)
    gid = np.zeros(1, np.int32)
    bodies = []
    k = 0
    for name, t, size, mass in shapes:
        for yaw in YAWS:
            x, y = sites[k % len(sites)]
            k += 1
            dist = mujoco.mj_ray(terrain_only, td, np.array([x+.0013, y+.0017, 60.]), np.array([0, 0, -1.]),
                                 None, 1, -1, gid)
            h = 60.-dist if dist >= 0 else -10.
            b = spec.worldbody.add_body(name=f'b{len(bodies)}', pos=[x, y, h+.3])
            b.add_freejoint()
            quat = np.zeros(4)
            # capsule axis is local z: lay it down (pitch 90 deg), then yaw
            mujoco.mju_euler2Quat(quat, np.radians([0., 90., yaw]), 'xyz')
            b.add_geom(type=mujoco.mjtGeom(t), size=size, quat=quat, mass=2*max(mass, .5), contype=2, conaffinity=1)
            bodies.append(dict(shape=name, yaw=yaw, xy=(float(x), float(y)), ground=float(h), radius=float(size[0]), mass=2*max(mass, .5)))
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    with wp.ScopedDevice('cpu'):
        m = mjwarp.put_model(mjm)
        d = mjwarp.put_data(mjm, mjd, nworld=1, nconmax=4096, njmax=8192)
        ids = 2+np.arange(len(bodies))
        pen = np.zeros(len(bodies)); lost = np.zeros(len(bodies), bool)
        for step in range(300):
            mjwarp.step(m, d)
            if step % 10 == 9:
                pos = d.xpos.numpy()[0, ids]
                for k, (b, p) in enumerate(zip(bodies, pos)):
                    dist = mujoco.mj_ray(terrain_only, td, np.array([p[0]+.0013, p[1]+.0017, 60.]), np.array([0, 0, -1.]),
                                         None, 1, -1, gid)
                    if dist < 0 or p[2] < b['ground']-.5:
                        lost[k] = lost[k] or p[2] < b['ground']-.5
                        continue
                    surface = 60.-dist
                    pen[k] = max(pen[k], surface-(p[2]-b['radius']))
    for b, x, l in zip(bodies, pen, lost):
        b['max_penetration'] = float(x); b['lost'] = bool(l)
    fell = [b for b in bodies if b['max_penetration'] > .03 or b['lost']]
    print('RESULT', json.dumps(dict(cap=cap, terrain=kind, bodies=len(bodies), fell_through=len(fell),
                                    max_penetration=float(pen.max()),
                                    worst=sorted(bodies, key=lambda b: -b["max_penetration"])[:3], all=bodies)), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
