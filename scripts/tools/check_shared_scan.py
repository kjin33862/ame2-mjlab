"""Check the shared static terrain BVH (sensors/shared_rays.py) against mjlab's per-world scan.

1. Same rays: an env using the backend's per-world render context (reference); after every
   step its prepared rays (grid, yaw alignment, drift) are also cast through the shared
   BVH into separate outputs, and distances, geom ids and normals are compared.
2. End to end: a second env with the shared BVH, same seed and actions; the actor and
   critic scan observations (heights after the invalid-ray rules) must match.

  .venv/bin/python scripts/tools/check_shared_scan.py --envs 64 --steps 200 [--stones box]
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', type=int, default=64)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--rows', type=int, default=4)
    ap.add_argument('--cols', type=int, default=12)
    ap.add_argument('--stones', default='hfield', choices=('hfield', 'box', 'mesh'))
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    import torch
    import warp as wp
    from ame2_mjlab.cli import configure_cache, set_stones
    configure_cache()
    from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
    from ame2_mjlab.tasks.g1.environment import Ame2Env
    from ame2_mjlab.sensors.shared_rays import SharedTerrainRays
    from ame2_mjlab.sensors.height_scan import scan_heights

    def make(shared):
        cfg = make_env_cfg('lab')
        cfg.scene.num_envs = args.envs
        cfg.seed = 0
        cfg.scene.terrain.source_cfg.num_rows = args.rows
        cfg.scene.terrain.source_cfg.num_cols = args.cols
        set_stones(cfg, args.stones)
        for s in cfg.scene.sensors:
            if hasattr(s, 'shared_terrain_bvh'):
                s.shared_terrain_bvh = shared
        torch.manual_seed(0)
        return Ame2Env(cfg, device=args.device)

    ref = make(False)
    names = ('height_scanner', 'height_scanner_critic')
    assert all(ref.scene[n].requires_sensor_context for n in names)
    shared = SharedTerrainRays(ref.sim.mj_model, ref.sim.wp_model, ref.sim.wp_device, {0})

    class Shim:
        def __init__(self, s):
            self._ray_pnt, self._ray_vec = s._ray_pnt, s._ray_vec
            self._ray_bodyexclude, self._geomgroup = s._ray_bodyexclude, s._geomgroup
            self._ray_dist = wp.zeros_like(s._ray_dist)
            self._ray_geomid = wp.zeros_like(s._ray_geomid)
            self._ray_normal = wp.zeros_like(s._ray_normal)

    shims = {n: Shim(ref.scene[n]) for n in names}
    rng = torch.Generator(device='cpu').manual_seed(1)
    nact = ref.action_manager.total_action_dim
    actions = [torch.randn(args.envs, nact, generator=rng).to(args.device)*.8 for _ in range(args.steps)]
    res = dict(envs=args.envs, steps=args.steps, stones=args.stones, rays_per_env=None,
               dist_max_abs=0., geomid_mismatch=0, normal_max_abs=0., miss_mismatch=0, rays=0, misses=0)
    ref.reset()
    ref_obs = []
    for t in range(args.steps):
        ref.step(actions[t])
        for n in names:
            s, sh = ref.scene[n], shims[n]
            shared.cast(sh)
            a, b = wp.to_torch(s._ray_dist), wp.to_torch(sh._ray_dist)
            hit = a >= 0
            res['miss_mismatch'] += int((hit != (b >= 0)).sum())
            res['dist_max_abs'] = max(res['dist_max_abs'], float((a-b)[hit].abs().max()) if hit.any() else 0.)
            res['geomid_mismatch'] += int((wp.to_torch(s._ray_geomid) != wp.to_torch(sh._ray_geomid))[hit].sum())
            res['normal_max_abs'] = max(res['normal_max_abs'], float((wp.to_torch(s._ray_normal)-wp.to_torch(sh._ray_normal))[hit].abs().max()) if hit.any() else 0.)
            res['rays'] += a.numel(); res['misses'] += int((~hit).sum())
            res['rays_per_env'] = a.shape[1]
        d = ref.scene['height_scanner'].data
        ref_obs.append((d.hit_pos_w[..., 2].clone(), d.pos_w[:, 2].clone(), (d.distances >= 0).clone(),
                        ref.scene['height_scanner_critic'].data.hit_pos_w[..., 2].clone(),
                        torch.as_tensor(ref.sim.data.qpos).clone()))
    ref.close()
    new = make(True)
    assert not any(new.scene[n].requires_sensor_context for n in names)
    assert new.scene.sensor_context is None
    new.reset()
    worst = 0.; worst_h = 0.; valid_mismatch = 0; qpos_max = 0.
    for t in range(args.steps):
        new.step(actions[t])
        d = new.scene['height_scanner'].data
        hz, pz, v, cz, q = ref_obs[t]
        qpos_max = max(qpos_max, float((q-torch.as_tensor(new.sim.data.qpos)).abs().max()))
        valid_mismatch += int((v != (d.distances >= 0)).sum())
        both = v & (d.distances >= 0)
        worst = max(worst, float((hz-d.hit_pos_w[..., 2])[both].abs().max()) if both.any() else 0.)
        worst = max(worst, float((pz-d.pos_w[:, 2]).abs().max()))
        worst = max(worst, float((cz-new.scene['height_scanner_critic'].data.hit_pos_w[..., 2]).abs().max()))
        # heights after the source's invalid-ray rules, with the bias draw held equal
        devs = [torch.device(args.device)] if args.device.startswith('cuda') else []
        with torch.random.fork_rng(devices=devs):           # leave the env's RNG stream untouched
            torch.manual_seed(t)
            h_ref = scan_heights(hz, pz, v)
            torch.manual_seed(t)
            h_new = scan_heights(d.hit_pos_w[..., 2], d.pos_w[:, 2], d.distances >= 0)
        worst_h = max(worst_h, float((h_ref-h_new).abs().max()))
    res.update(end_to_end_qpos_max_abs=qpos_max, end_to_end_hit_z_max_abs=worst, end_to_end_valid_mismatch=valid_mismatch,
               end_to_end_scan_height_max_abs=worst_h)
    new.close()
    print('RESULT', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
