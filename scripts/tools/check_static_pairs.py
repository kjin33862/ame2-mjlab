"""Check ame2_mjlab.static_pairs against the default put_model on a small model (CPU).

Model: one hardest-level stones tile with exact stone geoms (--stones box|mesh) plus one G1
per world. Compares the pair arrays the NXN broadphase reads, then steps both models from
the same state (G1s dropped onto stones and gaps with random actions) and compares contacts
and states every step.

  nice -n 10 .venv/bin/python scripts/tools/check_static_pairs.py --stones box
"""
import argparse
from copy import deepcopy
import importlib.util
import json
import pathlib

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stones', default='box', choices=('box', 'mesh'))
    ap.add_argument('--worlds', type=int, default=8)
    ap.add_argument('--steps', type=int, default=300)
    args = ap.parse_args()
    import mujoco
    import warp as wp
    import mujoco_warp as mjwarp
    from mujoco_warp._src.types import BroadphaseType, BroadphaseFilter
    from ame2_mjlab import static_pairs
    from ame2_mjlab.hfield_contacts import apply_hfield_contact_cap
    from ame2_mjlab.terrains import native
    from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1
    from ame2_mjlab.terrains.allocation import tile_plan
    apply_hfield_contact_cap()
    spec_ts = importlib.util.spec_from_file_location('ts', pathlib.Path(__file__).with_name('terrain_sample.py'))
    ts = importlib.util.module_from_spec(spec_ts); spec_ts.loader.exec_module(ts)

    cfg = deepcopy(AME2_TERRAINS_CFG_G1)
    r, c, f, d, s = max((p for p in tile_plan(cfg) if p[2] == 'stones'), key=lambda p: p[3])
    _, geoms = native.native_from_plan(cfg, f, d, s, r, c, pitch=.05, stones=args.stones)
    spec = mujoco.MjSpec.from_string(ts.terrain_document([([], [])]))
    spec.attach(native.tile_spec(geoms), prefix='t_', frame=spec.body('terrain').add_frame())
    spec.attach(ts.robot_spec(), prefix='g1/', frame=spec.worldbody.add_frame())
    m = spec.compile()
    joints, ctrl = ts.default_pose()

    wp.set_device('cpu')
    full = mjwarp.put_model(m)
    static_pairs.install()
    try:
        red = mjwarp.put_model(m)
    finally:
        static_pairs.uninstall()
    res = dict(stones=args.stones, ngeom=m.ngeom, full_pairs=int(len(full.nxn_geom_pair)),
               reduced_pairs=int(len(red.nxn_geom_pair)))
    for k in ('nxn_geom_pair_filtered', 'nxn_pairid_filtered'):
        a, b = getattr(full, k).numpy(), getattr(red, k).numpy()
        res[k+'_equal'] = bool(a.shape == b.shape and (a == b).all())
    res['geom_pair_type_count_equal'] = full.geom_pair_type_count == red.geom_pair_type_count
    res['filtered_pairs'] = int(len(red.nxn_geom_pair_filtered))

    rng = np.random.default_rng(0)
    xy = rng.uniform(-4, 4, (args.worlds, 2))+np.array(geoms[0].pos[:2])*0
    tile_c = np.mean([g.pos[:2] for g in geoms], 0)
    qpos0 = []
    for w in range(args.worlds):
        quat = np.zeros(4); mujoco.mju_euler2Quat(quat, rng.uniform(-.6, .6, 3), 'xyz')
        qpos0.append(np.concatenate([[*(tile_c+xy[w]), 1.2], quat, joints]))
    qpos0 = np.array(qpos0, np.float32)
    ctrl_seq = (ctrl+rng.normal(0, .5, (args.steps, args.worlds, len(ctrl)))).astype(np.float32)
    out = {}
    with wp.ScopedDevice('cpu'):
        for name, wm in (('full', full), ('reduced', red)):
            wm.opt.broadphase = BroadphaseType.NXN
            wm.opt.broadphase_filter = BroadphaseFilter.PLANE | BroadphaseFilter.SPHERE | BroadphaseFilter.AABB
            dd = mjwarp.put_data(m, mujoco.MjData(m), nworld=args.worlds, nconmax=512*args.worlds, njmax=4096*args.worlds)
            dd.qpos.assign(qpos0)
            rec = []
            for t in range(args.steps):
                dd.ctrl.assign(ctrl_seq[t])
                mjwarp.step(wm, dd)
                n = int(dd.nacon.numpy()[0])
                rec.append((dd.qpos.numpy().copy(), n, dd.contact.geom.numpy()[:n].copy(), dd.contact.dist.numpy()[:n].copy(),
                            dd.contact.worldid.numpy()[:n].copy()))
            out[name] = rec
    same_q = all(np.array_equal(a[0], b[0]) for a, b in zip(out['full'], out['reduced']))
    same_n = all(a[1] == b[1] for a, b in zip(out['full'], out['reduced']))

    def contact_set(x):
        return sorted(zip(x[4].tolist(), map(tuple, x[2].tolist()), np.round(x[3], 7).tolist()))
    same_c = all(contact_set(a) == contact_set(b) for a, b in zip(out['full'], out['reduced']))
    res.update(steps=args.steps, worlds=args.worlds, qpos_bitwise_equal=same_q, ncontact_equal=same_n,
               contact_sets_equal=same_c, total_contacts=int(sum(a[1] for a in out['full'])),
               max_qpos_diff=float(max(np.abs(a[0]-b[0]).max() for a, b in zip(out['full'], out['reduced']))))
    print('RESULT', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
