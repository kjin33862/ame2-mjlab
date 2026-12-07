"""Native-terrain review board: 12 active families x (easy, mid, hardest).

Tiles use the real board's seeds and difficulties (taken from tile_plan), placed
on a 3 x 12 sample grid. Writes to an output folder (default ~/ref/terrain_visual):

- sample_board.xml (+ assets/ G1 meshes): native terrain, G1 on each row's first
  tile, visual-only spheres at every target patch (red) and spawn origin (blue)
- <family>.png: source render | native render | |height error| map | centre profile
- errors.md / errors.json: per-tile height error (native vs source) and drop test

  MUJOCO_GL=egl .venv/bin/python scripts/terrain_sample.py [out_dir]
"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

LEVELS = ('easy', 'mid', 'hardest')
ROOT_HEIGHT = .76
GRID = .05
PROFILE_DY = .013
RGBA = dict(box=(.55, .62, .55, 1), sheared=(.85, .65, .35, 1), slab=(.85, .4, .35, 1),
            capped=(.85, .65, .35, 1), capped_hfield=(.95, .78, .3, 1), hfield=(.5, .56, .72, 1))
FRICTION = '1 0.005 0.0001'


def sample_cfg():
    from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1
    cfg = deepcopy(AME2_TERRAINS_CFG_G1)
    real = deepcopy(cfg)
    cfg.num_rows, cfg.num_cols = 3, 12
    return real, cfg


def pick(real):
    """(family, level, row, col, difficulty, seed, real_row, real_col) for the sample grid."""
    from ame2_mjlab.terrains.allocation import tile_plan, column_families
    families = list(dict.fromkeys(column_families(real)))
    plan = list(tile_plan(real))
    out = []
    for col, fam in enumerate(families):
        tiles = sorted((p for p in plan if p[2] == fam), key=lambda p: p[3])
        for row, idx in enumerate((0, len(tiles)//2, len(tiles)-1)):
            r, c, f, d, s = tiles[idx]
            out.append(dict(family=fam, level=LEVELS[row], row=row, col=col, difficulty=d, seed=s, real_row=r, real_col=c))
    return out


def build_tile(entry):
    from ame2_mjlab.terrains.native import native_from_plan
    _, cfg = sample_cfg()
    return native_from_plan(cfg, entry['family'], entry['difficulty'], entry['seed'], entry['row'], entry['col'])


def fmt(v):
    return ' '.join(f'{x:.9g}' for x in np.ravel(v))


def tile_xml(tag, geoms):
    import mujoco
    assets, bodies = [], []
    for k, g in enumerate(geoms):
        quat = np.zeros(4); mujoco.mju_mat2Quat(quat, g.rot.ravel())
        name = f'{tag}_{k}'
        common = (f'name="{name}" pos="{fmt(g.pos)}" quat="{fmt(quat)}" friction="{FRICTION}" condim="3" '
                  f'contype="1" conaffinity="1" group="0"')
        if g.kind == 'box':
            bodies.append(f'<geom type="box" size="{fmt(g.size)}" rgba="{fmt(RGBA[g.source])}" {common}/>')
        else:
            rgba = RGBA['capped_hfield' if g.source == 'capped' else 'hfield']
            nrow, ncol = g.data.shape
            assets.append(f'<hfield name="{name}_hf" nrow="{nrow}" ncol="{ncol}" size="{fmt(g.size)}" '
                          f'elevation="{fmt(g.data)}"/>')
            bodies.append(f'<geom type="hfield" hfield="{name}_hf" rgba="{fmt(rgba)}" {common}/>')
    return assets, bodies


def marker_xml(tag, tile):
    out = [f'<geom name="{tag}_spawn" type="sphere" size=".06" pos="{fmt(tile.origin+[0, 0, .06])}" '
           f'rgba=".15 .35 1 1" contype="0" conaffinity="0" group="2" mass="0"/>']
    for k, p in enumerate(tile.target_patches):
        out.append(f'<geom name="{tag}_target_{k}" type="sphere" size=".035" pos="{fmt(p+[0, 0, .035])}" '
                   f'rgba="1 .1 .1 1" contype="0" conaffinity="0" group="2" mass="0"/>')
    return out


def mujoco_options():
    from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
    o = make_env_cfg('lab').sim.mujoco
    return (f'<option timestep="{o.timestep}" integrator="{o.integrator}" impratio="{o.impratio}" cone="{o.cone}" '
            f'solver="{o.solver.capitalize()}" iterations="{o.iterations}" tolerance="{o.tolerance}" '
            f'ls_iterations="{o.ls_iterations}" ls_tolerance="{o.ls_tolerance}" ccd_iterations="{o.ccd_iterations}">'
            f'<flag sensor="disable" spring="disable"/></option>')


def terrain_document(parts, markers=(), extra_assets=()):
    assets = [a for p in parts for a in p[0]] + list(extra_assets)
    geoms = [b for p in parts for b in p[1]] + list(markers)
    return (f'<mujoco model="ame2_native_sample">{mujoco_options()}'
            '<visual><headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/><global offwidth="1600" offheight="1200"/></visual>'
            f'<asset>{"".join(assets)}</asset><worldbody><light pos="0 0 40" dir="0 0 -1" directional="true"/>'
            f'<body name="terrain">{"".join(geoms)}</body></worldbody></mujoco>')


def robot_spec():
    from mjlab.entity import Entity
    from ame2_mjlab.tasks.g1.robot import get_robot_cfg
    spec = Entity(get_robot_cfg()).spec
    for key in list(spec.keys):
        spec.delete(key)
    return spec


def default_pose():
    from mjlab.entity import Entity
    from ame2_mjlab.tasks.g1.robot import get_robot_cfg
    m = Entity(get_robot_cfg()).spec.compile()
    q = m.key_qpos[0].copy()
    ctrl = np.array([q[m.jnt_qposadr[m.actuator_trnid[a, 0]]] for a in range(m.nu)])
    return q[7:], ctrl


def statue_spec():
    """The mjlab G1 frozen in its nominal pose: each hinge's default angle is baked
    into its child body frame, then joints, actuators, sensors and cameras are removed
    and collisions disabled. Purely visual; root body pelvis sits at z = ROOT_HEIGHT."""
    import mujoco
    from mjlab.entity import Entity
    from ame2_mjlab.tasks.g1.robot import get_robot_cfg
    ref = Entity(get_robot_cfg()).spec.compile()
    default = {ref.joint(j).name: ref.key_qpos[0][ref.jnt_qposadr[j]] for j in range(ref.njnt)
               if ref.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
    spec = robot_spec()
    for body in spec.bodies:
        for joint in list(body.joints):
            if joint.type == mujoco.mjtJoint.mjJNT_HINGE:
                q = default[joint.name]
                rq = np.zeros(4); mujoco.mju_axisAngle2Quat(rq, np.asarray(joint.axis, float), q)
                R = np.zeros(9); mujoco.mju_quat2Mat(R, rq)
                Rb = np.zeros(9); mujoco.mju_quat2Mat(Rb, np.asarray(body.quat, float))
                p = np.asarray(joint.pos, float)
                body.pos = np.asarray(body.pos, float)+Rb.reshape(3, 3) @ (p-R.reshape(3, 3) @ p)
                nq = np.zeros(4); mujoco.mju_mulQuat(nq, np.asarray(body.quat, float), rq)
                body.quat = nq
            spec.delete(joint)
    for group in (spec.actuators, spec.sensors, spec.cameras):
        for item in list(group):
            spec.delete(item)
    spec.add_material(name='statue_white', rgba=[.95, .95, .97, 1.])
    for g in spec.geoms:
        g.contype = g.conaffinity = 0
        g.material = 'statue_white'
    spec.body('pelvis').pos = [0, 0, ROOT_HEIGHT]
    return spec, ref


def check_statue():
    """Statue geom poses must equal the jointed robot's at its default keyframe."""
    import mujoco
    spec, ref = statue_spec()
    s = spec.compile(); ds = mujoco.MjData(s); mujoco.mj_forward(s, ds)
    dr = mujoco.MjData(ref); mujoco.mj_resetDataKeyframe(ref, dr, 0); dr.qpos[:2] = 0; mujoco.mj_forward(ref, dr)
    assert s.ngeom == ref.ngeom and (s.geom_dataid == ref.geom_dataid).all()
    pairs = [(i, i) for i in range(s.ngeom)]   # same geoms, same order (visual meshes are unnamed)
    err = max(np.abs(ds.geom_xpos[i]-dr.geom_xpos[j]).max() for i, j in pairs)
    rot = max(np.abs(ds.geom_xmat[i]-dr.geom_xmat[j]).max() for i, j in pairs)
    return err, rot, len(pairs)


def with_statues(xml, entries, tiles):
    """One frozen G1 per tile spawn, a named camera per tile, and an overview camera."""
    import mujoco
    spec = mujoco.MjSpec.from_string(xml)
    for e in entries:
        tile = tiles[(e['row'], e['col'])][0]
        name = f'{e["level"]}_{e["family"]}'
        frame = spec.worldbody.add_frame(pos=list(tile.origin))
        spec.attach(statue_spec()[0], prefix=f'g1_{name}/', frame=frame)
        target = tile.origin+[0, 0, .8]
        eye = target+[-4.5, -3.5, 2.6]   # behind-left of the spawn; robot walks toward +x
        fwd = target-eye; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        spec.worldbody.add_camera(name=f'cam_{name}', pos=eye, xyaxes=[*right, *up])
    eye, target = np.array([-45., -100., 55.]), np.array([0., -20., 0.])
    fwd = target-eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
    spec.worldbody.add_camera(name='cam_overview', pos=eye, xyaxes=[*right, *np.cross(right, fwd)])
    return spec


def with_robots(xml, spawns):
    """Attach one mjlab G1 per spawn point; returns spec and home key qpos/ctrl."""
    import mujoco
    spec = mujoco.MjSpec.from_string(xml)
    joints, ctrl = default_pose()
    qpos, ctrls = [], []
    for k, p in enumerate(spawns):
        frame = spec.worldbody.add_frame(pos=list(p))   # qpos0 already shows the robot on its spawn
        spec.attach(robot_spec(), prefix=f'g1_{k}/', frame=frame)
        qpos += [*(p+[0, 0, ROOT_HEIGHT]), 1, 0, 0, 0, *joints]
        ctrls += list(ctrl)
    spec.add_key(name='home', qpos=qpos, ctrl=ctrls)
    return spec, np.array(qpos), np.array(ctrls)


# --------------------------------------------------------------------------- per-tile work

def native_heights(model, xy, z0=60.):
    import mujoco
    d = mujoco.MjData(model); mujoco.mj_forward(model, d)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, np.int32); vec = np.array([0., 0., -1.])
    out = np.empty(len(xy))
    for i, (x, y) in enumerate(xy):
        dist = mujoco.mj_ray(model, d, np.array([x, y, z0]), vec, group, 1, -1, gid)
        out[i] = z0-dist if dist >= 0 else np.inf
    return out


def source_heights(tile, xy):
    import trimesh
    from ame2_mjlab.terrains.flat_patches import MeshRaycaster
    return MeshRaycaster(trimesh.util.concatenate(tile.meshes)).heights(xy).astype(float)


def tile_grid(tile_center):
    g = np.arange(-6+GRID/2, 6, GRID)
    xx, yy = np.meshgrid(g+tile_center[0], g+tile_center[1], indexing='ij')
    return np.stack([xx.ravel(), yy.ravel()], 1), len(g)


def analyse(entry):
    """Height error and drop test for one sample tile (runs in a niced worker)."""
    import mujoco
    tile, geoms = build_tile(entry)
    center = np.array([(entry['row']-1)*12., (entry['col']-5.5)*12.])
    xml = terrain_document([tile_xml('t', geoms)])
    terrain = mujoco.MjModel.from_xml_string(xml)
    xy, n = tile_grid(center)
    hs, hn = source_heights(tile, xy), native_heights(terrain, xy)
    np.seterr(invalid='ignore')
    both = np.isfinite(hs) & np.isfinite(hn)
    err = np.abs(hn-hs)[both]
    prof_x = np.arange(-6, 6.0001, .01)+center[0]
    # Off the hfield grid lines: CPU mj_ray can miss an hfield exactly on a grid line.
    pxy = np.stack([prof_x, np.full_like(prof_x, center[1]+PROFILE_DY)], 1)
    out = dict(entry, geoms=len(geoms), kinds={k: sum(g.kind+':'+g.source == k for g in geoms)
                                                for k in sorted({g.kind+':'+g.source for g in geoms})},
               max_err=float(err.max()), mean_err=float(err.mean()), p99_err=float(np.percentile(err, 99)),
               frac_over_2cm=float((err > .02).mean()), hit_mismatch=float((np.isfinite(hs) != np.isfinite(hn)).mean()),
               shifted_vertices=int(sum(getattr(g, 'shifted_vertices', 0) for g in geoms)))
    arrays = dict(err_map=np.where(np.isfinite(hs) & np.isfinite(hn), np.abs(hn-hs), np.nan).reshape(n, n),
                  prof_x=prof_x-center[0], prof_src=source_heights(tile, pxy), prof_nat=native_heights(terrain, pxy))
    out['drop'] = drop_test(xml, tile.origin, tile)
    return out, arrays


def drop_test(xml, origin, tile, seconds=3.):
    import mujoco
    spec, qpos, ctrl = with_robots(xml, [origin])
    m = spec.compile(); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    pelvis = m.body('g1_0/pelvis').id
    robot_geoms = np.array([m.geom_bodyid[i] != 0 and m.body_rootid[m.geom_bodyid[i]] == pelvis for i in range(m.ngeom)])
    terrain_body = m.body('terrain').id
    max_pen = max_v = 0.; min_rel = np.inf; nan = False
    for _ in range(int(seconds/m.opt.timestep)):
        d.ctrl[:] = ctrl
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            nan = True; break
        for c in d.contact[:d.ncon]:
            if m.geom_bodyid[c.geom1] == terrain_body or m.geom_bodyid[c.geom2] == terrain_body:
                max_pen = max(max_pen, -c.dist)
        max_v = max(max_v, np.abs(d.qvel).max())
    # pelvis relative to the SOURCE surface below it (fall-through check)
    p = d.xpos[pelvis].copy()
    src = source_heights(tile, p[None, :2])[0]
    rel = p[2]-src if np.isfinite(src) else -np.inf
    # deepest robot collision geom centre below the SOURCE surface at its xy
    coll = [i for i in range(m.ngeom) if robot_geoms[i] and m.geom_contype[i]]
    gsrc = source_heights(tile, d.geom_xpos[coll, :2])
    below = np.where(np.isfinite(gsrc), gsrc-d.geom_xpos[coll, 2], 0.)
    upright = float(d.xmat[pelvis].reshape(3, 3)[2, 2])
    warnings = {mujoco.mjtWarning(i).name: int(d.warning[i].number) for i in range(len(d.warning)) if d.warning[i].number}
    fell_through = (not nan) and (rel < 0. or below.max() > .1)
    exploded = nan or max_v > 100. or max_pen > .05 or bool(warnings)
    return dict(seconds=seconds, final_pelvis_above_source_m=float(rel), upright_cos=upright,
                deepest_geom_below_source_m=float(below.max()),
                max_terrain_penetration_m=float(max_pen), max_abs_qvel=float(max_v), nan=nan, warnings=warnings,
                fell_through=bool(fell_through), exploded=bool(exploded), standing=bool(upright > .8 and rel > .5))


def _init():
    os.nice(10)
    import torch
    torch.set_num_threads(1)


# --------------------------------------------------------------------------- outputs

def render(model, center, data_qpos=None, size=(480, 640)):
    import mujoco
    d = mujoco.MjData(model)
    if data_qpos is not None:
        d.qpos[:] = data_qpos
    mujoco.mj_forward(model, d)
    r = mujoco.Renderer(model, *size)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [center[0]+1, center[1], .3]; cam.distance = 17.
    cam.azimuth, cam.elevation = 200., -38.
    opt = mujoco.MjvOption()
    r.update_scene(d, cam, opt)
    img = r.render().copy()
    r.close()
    return img


def source_model(tile, tag='s'):
    import mujoco
    spec = mujoco.MjSpec()
    spec.visual.headlight.ambient = [.45, .45, .45]; spec.visual.headlight.diffuse = [.6, .6, .6]
    body = spec.worldbody.add_body(name='terrain')
    for k, mesh in enumerate(tile.meshes):
        a = spec.add_mesh(name=f'{tag}{k}', uservert=np.asarray(mesh.vertices).ravel().tolist(),
                          userface=np.asarray(mesh.faces).ravel().tolist())
        a.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=a.name, contype=0, conaffinity=0,
                      rgba=[.6, .6, .6, 1], mass=0)
    for k, p in enumerate(tile.target_patches):
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.035, 0, 0], pos=p+[0, 0, .035], rgba=[1, .1, .1, 1],
                      contype=0, conaffinity=0, group=2, mass=0)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.06, 0, 0], pos=tile.origin+[0, 0, .06],
                  rgba=[.15, .35, 1, 1], contype=0, conaffinity=0, group=2, mass=0)
    return spec.compile()


def main(out):
    import mujoco
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    real, _ = sample_cfg()
    entries = pick(real)
    with ProcessPoolExecutor(min(16, len(entries)), mp_context=multiprocessing.get_context('spawn'),
                             initializer=_init) as pool:
        results = list(pool.map(analyse, entries))
    # Board MJCF with robots on each row's first tile.
    parts, markers, tiles = [], [], {}
    for e in entries:
        tile, geoms = build_tile(e)
        tag = f'r{e["row"]}_{e["family"]}'
        tiles[(e['row'], e['col'])] = (tile, geoms)
        parts.append(tile_xml(tag, geoms))
        markers += marker_xml(tag, tile)
    xml = terrain_document(parts, markers)
    spawns = [tiles[(r, 0)][0].origin for r in range(3)]
    err, rot, n = check_statue()
    if err > 1e-6 or rot > 1e-6:
        raise RuntimeError(f'statue pose mismatch: {err} m, {rot}')
    print(f'statue check: {n} geoms, max pos err {err:.2e} m, max rot err {rot:.2e}')
    spec = with_statues(xml, entries, tiles)
    spec.compiler.meshdir = 'assets'
    text = spec.to_xml()
    (out/'sample_board.xml').write_text(text)
    from mjlab.asset_zoo.robots.unitree_g1 import g1_constants
    src_assets = g1_constants.G1_XML.parent/'assets'
    if (out/'assets').exists():
        shutil.rmtree(out/'assets')
    shutil.copytree(src_assets, out/'assets')
    reloaded = mujoco.MjModel.from_xml_path(str(out/'sample_board.xml'))
    board_info = dict(ngeom=reloaded.ngeom, nhfield=reloaded.nhfield, nbody=reloaded.nbody, nq=reloaded.nq,
                      terrain_geoms=int(sum(reloaded.geom_bodyid[i] == reloaded.body('terrain').id and
                                            reloaded.geom_contype[i] for i in range(reloaded.ngeom))))
    # Overview render
    d = mujoco.MjData(reloaded); mujoco.mj_forward(reloaded, d)
    r = mujoco.Renderer(reloaded, 900, 1600); cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0]; cam.distance = 120; cam.azimuth, cam.elevation = 180, -50
    r.update_scene(d, cam); plt.imsave(out/'overview.png', r.render()); r.close()
    # Per-family figures
    by = {(res['row'], res['col']): (res, arr) for res, arr in results}
    families = list(dict.fromkeys(e['family'] for e in entries))
    for col, fam in enumerate(families):
        fig, axes = plt.subplots(3, 4, figsize=(22, 13), gridspec_kw=dict(width_ratios=[1, 1, .8, 1.3]))
        for row in range(3):
            res, arr = by[(row, col)]
            tile, geoms = tiles[(row, col)]
            center = np.array([(row-1)*12., (col-5.5)*12.])
            native = mujoco.MjModel.from_xml_string(terrain_document([tile_xml('t', geoms)], marker_xml('m', tile)))
            axes[row, 0].imshow(render(source_model(tile), center)); axes[row, 0].set_title(f'source mesh  {LEVELS[row]}  d={res["difficulty"]:.3f}')
            axes[row, 1].imshow(render(native, center)); axes[row, 1].set_title(f'native ({res["geoms"]} geoms)')
            for a in axes[row, :2]: a.axis('off')
            im = axes[row, 2].imshow(arr['err_map'].T, origin='lower', extent=[-6, 6, -6, 6], vmin=0, vmax=.1, cmap='magma')
            axes[row, 2].set_title(f'|native - source| height (m)\nmax {res["max_err"]:.3f} mean {res["mean_err"]:.4f}')
            axes[row, 2].set_xlabel('x (m, tile local)'); axes[row, 2].set_ylabel('y')
            fig.colorbar(im, ax=axes[row, 2], fraction=.046)
            ax = axes[row, 3]
            ax.plot(arr['prof_x'], np.where(np.isfinite(arr['prof_src']), arr['prof_src'], np.nan), lw=2.2, label='source', color='#444')
            ax.plot(arr['prof_x'], np.where(np.isfinite(arr['prof_nat']), arr['prof_nat'], np.nan), lw=1.1, label='native', color='#e07b00')
            ax.set_title(f'height profile along x through tile centre (y = {PROFILE_DY} m)'); ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
            ax.grid(alpha=.3); ax.legend(loc='best')
        fig.suptitle(f'{fam}: source vs native (exact box: grey-green, approximated box: orange, hfield: blue, hfield cap: yellow;'
                     ' red = target patches, blue = spawn)', fontsize=13)
        fig.tight_layout(); fig.savefig(out/f'{col:02d}_{fam}.png', dpi=80); plt.close(fig)
    rows = [res for res, _ in results]
    (out/'errors.json').write_text(json.dumps(dict(board=board_info, tiles=rows), indent=1))
    lines = ['| family | level | d | real (row,col) | geoms | kinds | max err (m) | mean err (m) | p99 (m) | >2 cm | hit mismatch | drop: pelvis above surface (m) | max pen (m) | max |qvel| | standing | fell through | exploded |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in sorted(rows, key=lambda r: (r['col'], r['row'])):
        dr = r['drop']
        kinds = ', '.join(f'{k.split(":")[1] if k.startswith("box") else k} {v}' for k, v in r['kinds'].items())
        lines.append(f'| {r["family"]} | {r["level"]} | {r["difficulty"]:.3f} | ({r["real_row"]},{r["real_col"]}) | {r["geoms"]} | {kinds} | '
                     f'{r["max_err"]:.3f} | {r["mean_err"]:.4f} | {r["p99_err"]:.3f} | {100*r["frac_over_2cm"]:.1f}% | {100*r["hit_mismatch"]:.2f}% | '
                     f'{dr["final_pelvis_above_source_m"]:.2f} | {dr["max_terrain_penetration_m"]:.3f} | {dr["max_abs_qvel"]:.1f} | '
                     f'{"yes" if dr["standing"] else "no"} | {"**YES**" if dr["fell_through"] else "no"} | {"**YES**" if dr["exploded"] else "no"} |')
    (out/'errors.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(board_info))
    print('\n'.join(lines))


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home()/'ref/terrain_visual')
