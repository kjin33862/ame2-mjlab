"""Render recorded diagnosis episodes (scripts/tools/spike_diagnosis.py --record DIR) as GIFs.

Each GIF shows the robot from a camera 2 m away, tracking the pelvis (left), next to the
same frame with the terrain drawn at 35 % opacity so bodies inside the solid stay visible
(right). Frames are every 20 ms step, played at 0.5x speed; tunnelling cases are cut to
the 1.5 s before entry and 1 s after it, and the entering body is marked in red.

  MUJOCO_GL=egl .venv/bin/python scripts/tools/render_spike_cases.py REC_DIR OUT_DIR ep00012_tunnel.npz ...

The whole-board model (REC_DIR/model.mjb) holds too much heightfield data for one GL
context (the robot meshes then never draw), so each episode is drawn on a cropped model:
the 3x3 tiles around the robot rebuilt from the same tile plan (geoms are in world
coordinates), plus the G1. The crop is checked against the board model by ray heights.
"""
import json
import pathlib
import sys

import numpy as np


def crop_model(board, xy, rows, cols):
    """Tiles within one tile of xy, rebuilt with the lab terrain settings, plus the G1."""
    from copy import deepcopy
    import importlib.util
    import mujoco
    from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
    from ame2_mjlab.terrains.allocation import tile_plan
    from ame2_mjlab.terrains.native import native_from_plan, tile_spec
    tcfg = make_env_cfg('lab').scene.terrain
    cfg = deepcopy(tcfg.source_cfg); cfg.num_rows, cfg.num_cols = rows, cols
    r0, c0 = int((xy[0]+rows*12/2)//12), int((xy[1]+cols*12/2)//12)
    spec_ts = importlib.util.spec_from_file_location('ts', pathlib.Path(__file__).with_name('terrain_sample.py'))
    ts = importlib.util.module_from_spec(spec_ts); spec_ts.loader.exec_module(ts)
    spec = mujoco.MjSpec.from_string(ts.terrain_document([([], [])]))
    tb = spec.body('terrain')
    for r, c, f, d, sd in tile_plan(cfg):
        if abs(r-r0) <= 1 and abs(c-c0) <= 1:
            _, geoms = native_from_plan(cfg, f, d, sd, r, c, pitch=tcfg.hfield_pitch, stones=tcfg.stones,
                                        stones_pitch=tcfg.stones_pitch)
            spec.attach(tile_spec(geoms), prefix=f't{r}_{c}_', frame=tb.add_frame())
    spec.attach(ts.robot_spec(), prefix='g1/', frame=spec.worldbody.add_frame())
    m = spec.compile()
    jb = [board.joint(j).name.split('/')[-1] for j in range(board.njnt) if board.jnt_bodyid[j] > 1]
    jc = [m.joint(j).name.split('/')[-1] for j in range(m.njnt) if m.jnt_bodyid[j] > 1]
    if jb != jc or board.nq != m.nq:
        raise RuntimeError('robot joint layout differs between the board model and the crop')
    # same terrain under the robot: ray heights on a 1 m grid around xy (robot out of the way)
    db, dm = mujoco.MjData(board), mujoco.MjData(m)
    for mm, dd in ((board, db), (m, dm)):
        dd.qpos[2] = 300.; mujoco.mj_forward(mm, dd)
    g = np.zeros(1, np.int32); worst = 0.
    for dx in np.linspace(-3, 3, 13):
        for dy in np.linspace(-3, 3, 13):
            p = np.array([xy[0]+dx+1e-3, xy[1]+dy+2e-3, 50.])
            hb = mujoco.mj_ray(board, db, p, np.array([0, 0, -1.]), None, 1, -1, g)
            hm = mujoco.mj_ray(m, dm, p, np.array([0, 0, -1.]), None, 1, -1, g)
            worst = max(worst, abs(hb-hm))
    if worst > 1e-3:
        raise RuntimeError(f'crop terrain differs from the board model by {worst:.3f} m')
    return m


def main():
    rec, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    rows, cols = int(sys.argv[3]), int(sys.argv[4])
    files = sys.argv[5:]
    out.mkdir(parents=True, exist_ok=True)
    import mujoco
    import imageio.v2 as imageio
    index = {e['file']: e for e in json.load(open(rec/'index.json'))['episodes']}
    board = mujoco.MjModel.from_binary_path(str(rec/'model.mjb'))
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 2.0, -20.
    for f in files:
        info = index[f]
        q = np.load(rec/f)['qpos']
        m = crop_model(board, q[0, :2], rows, cols)
        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
        d = mujoco.MjData(m)
        pelvis = next(b for b in range(m.nbody) if m.body(b).name.endswith('pelvis'))
        robot = {b for b in range(m.nbody) if m.body_rootid[b] == pelvis}
        terrain_geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] not in robot])
        rgba0 = m.geom_rgba.copy()
        r = mujoco.Renderer(m, 360, 480)
        entry = info.get('entry')
        if entry:
            lo, hi = max(0, entry['entry_step']-75), min(len(q), entry['flag_step']+50)
            mark = [g for g in range(m.ngeom) if m.geom_bodyid[g] in robot and m.body(m.geom_bodyid[g]).name.endswith(entry['body'])]
        else:
            lo, hi, mark = max(0, len(q)-150), len(q), []
        frames = []
        cam.azimuth = 135.
        for t in range(lo, hi):
            d.qpos[:] = q[t]
            mujoco.mj_forward(m, d)
            cam.lookat[:] = d.xpos[pelvis]
            halves = []
            for alpha in (1., .35):
                m.geom_rgba[:] = rgba0
                m.geom_rgba[terrain_geoms, 3] = alpha
                m.geom_rgba[mark] = (1, 0, 0, 1)
                r.update_scene(d, cam)
                halves.append(r.render().copy())
            frames.append(np.concatenate(halves, 1))
            cam.azimuth += .3
        name = out/(pathlib.Path(f).stem+'.gif')
        imageio.mimsave(name, frames[::1], duration=40, loop=0)   # 20 ms steps shown 40 ms: 0.5x
        print(name, len(frames), 'frames', json.dumps(entry) if entry else 'normal fall', flush=True)


if __name__ == '__main__':
    main()
