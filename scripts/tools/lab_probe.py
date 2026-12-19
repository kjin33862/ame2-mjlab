"""Bounded stage-8 lab probes on the full, unchanged 10x60 board.

Measurement only: no profile, terrain, model or PPO setting is changed apart
from the explicit environment-count override for the probe process. Outputs go
to an ignored directory (default logs/stage8). Run each probe in its own process:

  .venv/bin/python scripts/tools/lab_probe.py terrain --num-envs 1
  .venv/bin/python scripts/tools/lab_probe.py probe --num-envs 1024 --iterations 3

`terrain` records static board resources (meshes, convex pieces, triangle flexes,
geoms, capacities), VRAM after load and physics step time. `probe` warms
reset/step/rays, builds actor+critic, the T=24 rollout buffers and runs complete
learning iterations (rollout + all PPO minibatch forward/backward passes),
recording peak process VRAM and seconds per iteration. `--checks` adds GPU
correctness checks (finite values, 23-term sums, capacities, terrain collision
paths, checkpoint save/load round trip).
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np


class VramSampler:
    """Samples this process's and the device's used memory via nvidia-smi."""

    def __init__(self, period=.25):
        self.pid, self.period = os.getpid(), period
        self.peak_process_mib = self.peak_device_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def sample(self):
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True).stdout
        process = sum(int(m) for p, m in (line.split(', ') for line in apps.strip().splitlines() if line)
                      if int(p) == self.pid)
        device = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True).stdout.split()[0])
        self.peak_process_mib = max(self.peak_process_mib, process)
        self.peak_device_mib = max(self.peak_device_mib, device)
        return process, device

    def _run(self):
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.period)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def sync(device):
    import torch
    import warp as wp
    if str(device).startswith('cuda'):
        wp.synchronize_device(device)
        torch.cuda.synchronize(device)


def model_stats(env):
    import mujoco
    m = env.sim.mj_model
    terrain_body = m.body('terrain').id
    terrain = np.flatnonzero(m.geom_bodyid == terrain_body)
    types = {mujoco.mjtGeom(t).name.replace('mjGEOM_', '').lower(): int((m.geom_type[terrain] == t).sum())
             for t in np.unique(m.geom_type[terrain])}
    d = env.sim.wp_data
    return dict(ngeom=int(m.ngeom), terrain_geoms=int(len(terrain)), terrain_geom_types=types,
                nhfield=int(m.nhfield), nhfielddata=int(m.nhfielddata),
                nmesh=int(m.nmesh), nmeshvert=int(m.nmeshvert), nmeshface=int(m.nmeshface),
                nflex=int(m.nflex), nflexvert=int(m.nflexvert), nflexelem=int(m.nflexelem),
                nbody=int(m.nbody), nv=int(m.nv),
                terrain_cfg=dict(collision=env.cfg.scene.terrain.collision, hfield_pitch=env.cfg.scene.terrain.hfield_pitch,
                                 stones=env.cfg.scene.terrain.stones, stones_pitch=env.cfg.scene.terrain.stones_pitch),
                nconmax_per_env=env.cfg.sim.nconmax, njmax_per_env=env.cfg.sim.njmax,
                naconmax_total=int(d.naconmax), njmax=int(d.njmax),
                contact_sensor_maxmatch=env.cfg.sim.contact_sensor_maxmatch,
                cuda_graph=bool(env.sim.use_cuda_graph))


def contact_usage(env):
    import torch
    d = env.sim.wp_data
    nacon = int(env.sim.data.nacon.item())
    nefc = env.sim.data.nefc
    flex = d.contact.flex.numpy()[:nacon] if nacon else None
    out = dict(nacon=nacon, naconmax=int(d.naconmax), max_nefc=int(torch.as_tensor(nefc).max()), njmax=int(d.njmax))
    if flex is not None and env.sim.mj_model.nflex:
        out['flex_contacts'] = int(((flex[:, 0] >= 0) | (flex[:, 1] >= 0)).sum())
        out['geom_contacts'] = nacon-out['flex_contacts']
    return out


def make_env(num_envs, device, wrap=False, pitch=None, stones=None, stones_pitch=None, hfield_max_contacts=None):
    from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
    from ame2_mjlab.tasks.g1.environment import Ame2Env
    cfg = make_env_cfg('lab')
    cfg.scene.num_envs = num_envs  # explicit probe override; board unchanged
    if pitch is not None:
        cfg.scene.terrain.hfield_pitch = pitch
    if stones is not None:
        cfg.scene.terrain.stones = stones
    if stones_pitch is not None:
        cfg.scene.terrain.stones_pitch = stones_pitch
    if hfield_max_contacts is not None:
        cfg.ame2_hfield_max_contacts = hfield_max_contacts
    env = Ame2Env(cfg, device=device)
    if wrap:
        from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
        return env, RslRlVecEnvWrapper(env, clip_actions=100.)
    return env, None


def time_physics(env, device, steps):
    """Time raw physics substeps and the flex narrowphase kernel in isolation."""
    from mujoco_warp._src.collision_flex import flex_narrowphase
    import mujoco_warp as mjwarp
    sync(device); t = time.perf_counter()
    for _ in range(steps): env.sim.step()
    sync(device); substep = (time.perf_counter()-t)/steps
    sync(device); t = time.perf_counter()
    for _ in range(steps): mjwarp.collision(env.sim.wp_model, env.sim.wp_data)
    sync(device); collision = (time.perf_counter()-t)/steps
    sync(device); t = time.perf_counter()
    for _ in range(steps): flex_narrowphase(env.sim.wp_model, env.sim.wp_data)
    sync(device); flex = (time.perf_counter()-t)/steps
    env.sim.forward()  # restore consistent contacts after the diagnostic launches
    return dict(physics_substep_s=substep, collision_only_s=collision, flex_narrowphase_only_s=flex)


def terrain(args):
    import torch
    out = dict(mode='terrain', num_envs=args.num_envs, device=args.device)
    with VramSampler() as vram:
        base = vram.sample()[1]
        t = time.perf_counter()
        env, _ = make_env(args.num_envs, args.device, pitch=args.hfield_pitch, stones=args.stones, stones_pitch=args.stones_pitch,
                           hfield_max_contacts=args.hfield_max_contacts)
        out['build_s'] = time.perf_counter()-t
        sync(args.device)
        out['model'] = model_stats(env)
        out['process_vram_after_load_mib'], device_used = vram.sample()
        out['device_vram_before_mib'], out['device_vram_after_load_mib'] = base, device_used
        out['torch_allocated_after_load_bytes'] = torch.cuda.memory_allocated(args.device)
        env.reset()
        zero = torch.zeros(args.num_envs, 29, device=args.device)
        with torch.inference_mode():
            for _ in range(3): env.step(zero)
            sync(args.device); t = time.perf_counter()
            for _ in range(args.steps): env.step(zero)
            sync(args.device)
        out['env_policy_step_s'] = (time.perf_counter()-t)/args.steps
        out.update(time_physics(env, args.device, args.steps*4))
        out['contacts'] = contact_usage(env)
        if args.checks:
            out['broadphase_equivalence'] = broadphase_equivalence(env)
        out['process_vram_peak_mib'] = vram.peak_process_mib
        out['device_vram_peak_mib'] = vram.peak_device_mib
    env.close()
    return out


def probe(args):
    import torch
    from ame2_mjlab.learning.runner import TeacherRunner
    from ame2_mjlab.tasks.g1.rl_cfg import run_config
    out = dict(mode='probe', num_envs=args.num_envs, device=args.device, iterations=args.iterations, micro_batches=args.micro_batches)
    run = run_config('lab').to_dict()
    with VramSampler() as vram:
        t = time.perf_counter()
        env, wrapped = make_env(args.num_envs, args.device, wrap=True, pitch=args.hfield_pitch, stones=args.stones, stones_pitch=args.stones_pitch,
                           hfield_max_contacts=args.hfield_max_contacts)
        out['build_s'] = time.perf_counter()-t
        out['process_vram_after_env_mib'] = vram.sample()[0]
        out['model'] = model_stats(env)
        runner = TeacherRunner(wrapped, run, None, args.device, micro_batches=args.micro_batches)
        out['process_vram_after_runner_mib'] = vram.sample()[0]
        timings = dict(update=[])
        update = runner.alg.update

        def timed_update():
            sync(args.device); s = time.perf_counter()
            metrics = update()
            sync(args.device); timings['update'].append(time.perf_counter()-s)
            return metrics
        runner.alg.update = timed_update
        # Warm-up iteration: reset/step/rays, kernel compilation, rollout and update.
        t = time.perf_counter()
        runner.learn(1, init_at_random_ep_len=True)
        sync(args.device)
        out['warmup_iteration_s'] = time.perf_counter()-t
        out['process_vram_after_warmup_mib'] = vram.sample()[0]
        iteration_s = []
        for _ in range(args.iterations):
            sync(args.device); t = time.perf_counter()
            runner.learn(1)
            sync(args.device); iteration_s.append(time.perf_counter()-t)
        out['iteration_s'] = iteration_s
        out['update_s'] = timings['update'][1:]
        out['s_per_iteration'] = sum(iteration_s)/len(iteration_s)
        out['s_update'] = sum(out['update_s'])/len(out['update_s'])
        out['s_rollout'] = out['s_per_iteration']-out['s_update']
        out['steps_per_s'] = args.num_envs*run['num_steps_per_env']/out['s_per_iteration']
        out['contacts'] = contact_usage(env)
        out['torch_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(args.device)
        out['torch_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(args.device)
        out['process_vram_peak_before_checks_mib'] = vram.peak_process_mib
        save(args, out)    # keep timings/VRAM even if a check fails
        if args.checks:
            try:
                out['checks'] = checks(env, wrapped, runner, run, args)
            except Exception as e:
                out['checks_error'] = repr(e)[:500]
        out['process_vram_peak_mib'] = vram.peak_process_mib
        out['device_vram_peak_mib'] = vram.peak_device_mib
    env.close()
    return out


def checks(env, wrapped, runner, run, args):
    import torch
    from ame2_mjlab.mdp.rewards import REWARD_NAMES
    result = {}
    obs = wrapped.get_observations()
    max_nacon = max_nefc = flex_contacts = geom_contacts = 0
    sums_ok = finite = True
    with torch.inference_mode():
        for _ in range(args.check_steps):
            obs, reward, dones, extras = wrapped.step(runner.alg.act(obs.to(args.device)))
            comps = extras['reward_components']
            finite &= bool(torch.isfinite(reward).all() and torch.isfinite(comps).all()
                           and all(torch.isfinite(v).all() for v in obs.values()))
            sums_ok &= comps.shape[-1] == 23 and bool(torch.allclose(comps.sum(-1), reward, atol=1e-5, rtol=1e-5))
            usage = contact_usage(env)
            max_nacon, max_nefc = max(max_nacon, usage['nacon']), max(max_nefc, usage['max_nefc'])
            flex_contacts += usage.get('flex_contacts', 0); geom_contacts += usage.get('geom_contacts', usage['nacon'])
    result.update(steps=args.check_steps, finite_obs_rewards=finite, components_sum_to_reward=sums_ok,
                  reward_names_match=tuple(env.reward_manager.active_terms) == REWARD_NAMES,
                  max_nacon=max_nacon, naconmax=int(env.sim.wp_data.naconmax),
                  max_nefc_per_env=max_nefc, njmax_per_env=int(env.sim.wp_data.njmax),
                  capacity_ok=max_nacon <= env.sim.wp_data.naconmax and max_nefc <= env.sim.wp_data.njmax,
                  flex_triangle_contacts_seen=flex_contacts, geom_terrain_or_self_contacts_seen=geom_contacts)
    # Terrain collision path check: drop each robot onto its tile; count which path touches it.
    result['collision_paths'] = collision_paths(env)
    # Checkpoint round trip (ignored output dir, removed after the check).
    from ame2_mjlab.learning.runner import TeacherRunner
    path = Path(args.out_dir)/f'probe_ckpt_{os.getpid()}.pt'
    runner.save(path)
    other = TeacherRunner(wrapped, run, None, args.device)
    other.load(path)
    same = all(torch.equal(a, b) for a, b in zip(runner.alg.actor.state_dict().values(),
                                                 other.alg.actor.state_dict().values()))
    same &= all(torch.equal(a, b) for a, b in zip(runner.alg.critic.state_dict().values(),
                                                  other.alg.critic.state_dict().values()))
    result['checkpoint'] = dict(params_equal=same, iteration=other.current_learning_iteration,
                                entropy_equal=other.alg.entropy_coef == runner.alg.entropy_coef,
                                lr_equal=other.alg.learning_rate == runner.alg.learning_rate,
                                metadata_reward_order=other.metadata['reward_names'] == list(REWARD_NAMES))
    path.unlink()
    return result


def broadphase_equivalence(env):
    """Same state: contacts from the backend default broadphase vs the configured one."""
    import mujoco_warp as mjwarp
    from mujoco_warp._src.types import BroadphaseType, BroadphaseFilter
    m, d = env.sim.wp_model, env.sim.wp_data
    saved = (m.opt.broadphase, m.opt.broadphase_filter)
    qpos, qvel = d.qpos.numpy().copy(), d.qvel.numpy().copy()
    sets = {}
    for name, bp, flt in [('default_SAP_SEGMENTED_OBB', BroadphaseType.SAP_SEGMENTED,
                           BroadphaseFilter.PLANE | BroadphaseFilter.SPHERE | BroadphaseFilter.OBB),
                          ('configured', *saved)]:
        m.opt.broadphase, m.opt.broadphase_filter = bp, flt
        d.qpos.assign(qpos); d.qvel.assign(qvel)
        mjwarp.kinematics(m, d); mjwarp.com_pos(m, d); mjwarp.collision(m, d)
        n = int(d.nacon.numpy()[0])
        g = d.contact.geom.numpy()[:n]; w = d.contact.worldid.numpy()[:n]
        sets[name] = {(int(a), int(min(x, y)), int(max(x, y))) for a, (x, y) in zip(w, g)}
    m.opt.broadphase, m.opt.broadphase_filter = saved
    env.sim.forward()
    a, b = sets['default_SAP_SEGMENTED_OBB'], sets['configured']
    return dict(configured=f'{saved[0].name}/{int(saved[1])}', default_contacts=len(a), configured_contacts=len(b),
                only_default=len(a-b), only_configured=len(b-a))


def collision_paths(env):
    """Per-family envs currently touching each terrain collision geom type (box/hfield/mesh)."""
    import mujoco
    terrain = env.scene.terrain
    m, d = env.sim.mj_model, env.sim.wp_data
    nacon = int(env.sim.data.nacon.item())
    geom = d.contact.geom.numpy()[:nacon]; world = d.contact.worldid.numpy()[:nacon]
    terrain_body = m.body('terrain').id
    families = np.array(terrain.column_names)[terrain.terrain_types.cpu().numpy()]
    out = {}
    for fam in sorted(set(families)):
        envs = set(np.nonzero(families == fam)[0])
        row = dict(envs=len(envs))
        for t in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_HFIELD, mujoco.mjtGeom.mjGEOM_MESH):
            hit = np.zeros(len(geom), bool)
            for side in (0, 1):
                g = geom[:, side]
                ok = g >= 0
                hit[ok] |= (m.geom_bodyid[g[ok]] == terrain_body) & (m.geom_type[g[ok]] == t)
            row['touching_'+mujoco.mjtGeom(t).name.replace('mjGEOM_', '').lower()] = len(set(world[hit]) & envs)
        out[fam] = row
    return out


def save(args, out):
    out = dict(out, pid=os.getpid())
    (Path(args.out_dir)/f'{args.mode}_{args.num_envs}{args.tag}.json').write_text(json.dumps(out, indent=2, default=str))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('terrain', 'probe'))
    p.add_argument('--num-envs', type=int, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--iterations', type=int, default=3)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--checks', action='store_true')
    p.add_argument('--check-steps', type=int, default=48)
    p.add_argument('--out-dir', default='logs/stage8')
    p.add_argument('--hfield-pitch', type=float)
    p.add_argument('--stones', choices=('mesh', 'box', 'hfield'))
    p.add_argument('--stones-pitch', type=float)
    p.add_argument('--micro-batches', type=int, default=1)
    p.add_argument('--hfield-max-contacts', type=int)
    p.add_argument('--tag', default='')
    args = p.parse_args()
    if not 1 <= args.iterations <= 10 or not 1 <= args.steps <= 200:
        raise ValueError('Probes are bounded: 1..10 iterations, 1..200 steps')
    from ame2_mjlab.cli import configure_cache
    configure_cache()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out = terrain(args) if args.mode == 'terrain' else probe(args)
    out['pid'] = os.getpid()
    text = json.dumps(out, indent=2, default=str)
    save(args, out)
    print(text)


if __name__ == '__main__':
    main()
