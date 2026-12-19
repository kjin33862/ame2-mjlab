"""CPU evaluation watcher for a lab training run (logging only; never touches training).

At each new checkpoint (model_<it>.pt) in the run's log dir, the policy is evaluated on a
fixed eval board on the CPU and the results go to a separate W&B run in the training run's
group (`<run>_eval`, same project):

- board: the families stair_up, stair_down, stones, gap, climb_up, rough, one column each,
  10 difficulty rows as in training; evaluated tiles: mid (row 5) and hardest (row 9);
- same physics/terrain settings as training (native terrain, stones as exact boxes with the
  static pair table, shared scan BVH, raised hfield contact cap, timestep, decimation);
  play-mode observations (no corruption/noise schedules, no drift, no action delay, no
  startup randomization) and deterministic actions; the terrain curriculum is off so
  every env stays on its tile;
- per tile --per-tile envs, one 16 s episode each. Per family and per tile:
  success rate (at the end of the episode the goal is within 0.5 m and 0.5 rad, the
  source's at-goal test), final goal distance, fall rate (early_gravity, early_hip_acc or
  early_illegal_contact), and termination counts;
- gait quality per tile over the moving part of every env's episode (ame2_mjlab.gait_metrics):
  speed toward the goal, step length, cadence, swing-foot clearance, torso pitch and the
  two-foot-landing fraction (touchdowns from foot contact force > 1 N); per family the mean of
  its tiles, logged next to success/fall;
- one video per tile of the tile's best episode: the env that reached the goal earliest among
  the successful ones, else the env with the smallest final goal distance. Every env's qpos is
  kept in CPU memory every 2 steps during the eval; only the chosen env is replayed and
  rendered afterwards (OSMesa, CPU), with the goal (green disc, heading arrow) drawn in.
- goal filter (eval only; ame2_mjlab.eval_goals, off with --no-goal-filter): the inherited patch
  sampler tests only a ring around each goal patch, never its centre. Patches of the evaluated tiles
  whose centre has no surface or lies more than 5 cm below the ring's lowest point (in a hole, over
  void) are never drawn as goals; the draw is otherwise the source's (cone, then any patch).

Throttle: the training log's iteration rate is measured while idle; if it drops by more
than 5 % while evaluating, the evaluation pauses (sleeps) between chunks of steps.

  MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES= nice -n 10 .venv/bin/python scripts/eval_watcher.py \\
      --run-dir logs/ame2/<run> --train-log logs/ame2/<run>.log --stones box
"""
import argparse
import json
import os
import pathlib
import re
import time

import numpy as np

FAMILIES = ('stair_up', 'stair_down', 'stones', 'gap', 'climb_up', 'rough')
ROWS = {'mid': 5, 'hardest': 9}
FALL = ('early_gravity', 'early_hip_acc', 'early_illegal_contact')


class TrainingRate:
    """Iterations per second of the training run, from its log (lines 'iteration N ...')."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.samples = []

    def count(self):
        try:
            with open(self.path, 'rb') as f:
                f.seek(max(0, os.path.getsize(self.path)-20000))
                tail = f.read().decode(errors='ignore')
            its = [int(m) for m in re.findall(r'^iteration (\d+) ', tail, re.M)]
            return its[-1] if its else 0
        except OSError:
            return 0

    def sample(self):
        self.samples.append((time.time(), self.count()))
        self.samples = self.samples[-200:]

    def rate(self, since):
        pts = [(t, n) for t, n in self.samples if t >= since]
        if len(pts) < 2 or pts[-1][1] == pts[0][1]:
            return None
        return (pts[-1][1]-pts[0][1])/(pts[-1][0]-pts[0][0])


def build_env(args):
    import torch
    from ame2_mjlab.cli import set_terrain
    from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
    from ame2_mjlab.tasks.g1.environment import Ame2Env
    from copy import deepcopy
    cfg = make_env_cfg('lab', play=True)
    set_terrain(cfg, args.terrain_profile, args.stones)
    from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1
    board = deepcopy(AME2_TERRAINS_CFG_G1)
    subs = {k: board.sub_terrains[k] for k in FAMILIES}
    for s in subs.values():
        s.proportion = 1.
    board.sub_terrains = subs
    board.num_rows, board.num_cols = 10, len(FAMILIES)
    cfg.scene.terrain.source_cfg = board
    cfg.curriculum = {}
    tiles = [(fam, name, row, col) for col, fam in enumerate(FAMILIES) for name, row in ROWS.items()]
    cfg.scene.num_envs = len(tiles)*args.per_tile
    cfg.seed = 0
    env = Ame2Env(cfg, device='cpu')
    terrain = env.scene.terrain
    assert tuple(terrain.column_names) == FAMILIES, terrain.column_names
    levels = torch.tensor([row for _, _, row, _ in tiles for _ in range(args.per_tile)])
    types = torch.tensor([col for _, _, _, col in tiles for _ in range(args.per_tile)])
    terrain.terrain_levels[:] = levels
    terrain.terrain_types[:] = types
    terrain.env_origins[:] = terrain.terrain_origins[levels, types]
    return env, tiles


def evaluate(env, tiles, checkpoint, args, rate, baseline, out_dir):
    import torch
    # The env is reused across checkpoints: its buffers become inference tensors during the
    # first evaluation, so every later reset must also run in inference mode.
    with torch.inference_mode():
        return _evaluate(env, tiles, checkpoint, args, rate, baseline, out_dir)


def _evaluate(env, tiles, checkpoint, args, rate, baseline, out_dir):
    import torch
    import mujoco
    import imageio.v2 as imageio
    from ame2_mjlab.tasks.g1.rl_cfg import run_config
    from ame2_mjlab.learning.runner import TeacherRunner
    from ame2_mjlab.mdp.terminations import TERMINATION_NAMES
    from ame2_mjlab import gait_metrics as gm
    from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
    wrapped = RslRlVecEnvWrapper(env, clip_actions=100.)
    runner = TeacherRunner(wrapped, run_config('lab').to_dict(), device='cpu')
    runner.load_policy(checkpoint)        # actor weights only
    policy = runner.get_inference_policy()
    n = env.num_envs
    obs, _ = wrapped.reset()
    cmd_term = env.command_manager.get_term('base_pose')
    goal_pos = cmd_term.target.clone().numpy()         # world goal; fixed for the episode (resampled at 16.01 s)
    goal_heading = cmd_term.heading.clone().numpy()
    done_once = torch.zeros(n, dtype=torch.bool)
    final_d = torch.full((n,), float('nan')); final_h = torch.full((n,), float('nan'))
    first_at_goal = torch.full((n,), -1)                   # first step within 0.5 m and 0.5 rad
    ep_steps = torch.zeros(n, dtype=torch.long)
    reason = ['']*n
    qpos_log = []                                          # [frame][env, nq] on CPU, every 2 steps (25 fps)
    alive_log = []
    # gait metrics (all envs, every step, CPU): state before the step, foot contacts of the step
    robot = env.scene['robot']
    sensor = env.scene['contacts']
    snames = [nm.split('/')[-1] for nm in sensor.primary_names]
    foot_s = [snames.index('left_ankle_roll_link'), snames.index('right_ankle_roll_link')]
    foot_b = [robot.body_names.index('left_ankle_roll_link'), robot.body_names.index('right_ankle_roll_link')]
    torso_b = robot.body_names.index('torso_link')
    g_alive, g_root, g_vel, g_feet, g_quat, g_contact = [], [], [], [], [], []
    steps = min(int(env.max_episode_length)+2, args.max_steps or 10**9)
    t_eval = time.time(); paused = 0.
    with torch.inference_mode():
        for t in range(steps):
            cmd = env.command_manager.get_command('base_pose')
            dist, head = cmd[:, :2].norm(dim=1), cmd[:, 3].abs()
            reached = (dist < .5) & (head < .5) & ~done_once & (first_at_goal < 0)
            first_at_goal[reached] = t
            d_ = robot.data
            g_alive.append((~done_once).numpy().copy()); g_root.append(d_.root_link_pos_w.numpy().copy())
            g_vel.append(d_.root_link_lin_vel_w[:, :2].numpy().copy()); g_feet.append(d_.body_link_pos_w[:, foot_b].numpy().copy())
            g_quat.append(d_.body_link_quat_w[:, torso_b].numpy().copy())
            obs, _, dones, extras = wrapped.step(policy(obs))
            # force history [env, body, substep, 3], index 0 = most recent -> chronological
            g_contact.append((sensor.data.force_history[:, foot_s].norm(dim=-1) > 1.).flip(-1).numpy().copy())
            flags = env.termination_manager
            ep_steps[~done_once] += 1
            for e in torch.nonzero(dones.bool() & ~done_once).flatten().tolist():
                done_once[e] = True
                final_d[e], final_h[e] = dist[e], head[e]
                terms = [k for k in TERMINATION_NAMES if bool(flags.get_term(k)[e])]
                reason[e] = terms[0] if terms else 'unknown'
            if t % 2 == 0:
                qpos_log.append(np.array(env.sim.data.qpos, dtype=np.float32))
                alive_log.append((~done_once).numpy().copy())
            if done_once.all():
                break
            if t % 50 == 49:
                paused += throttle(rate, baseline, args)
    if not done_once.all():                                # --max-steps test runs: close open episodes
        cmd = env.command_manager.get_command('base_pose')
        live = ~done_once
        final_d[live], final_h[live] = cmd[live, :2].norm(dim=1), cmd[live, 3].abs()
    t_sim = time.time()-t_eval
    gait_env = gait_sums(env, goal_pos, g_alive, g_root, g_vel, g_feet, g_quat, g_contact)
    rows, per_tile, best = {}, [], []
    for k, (fam, name, row, col) in enumerate(tiles):
        ids = list(range(k*args.per_tile, (k+1)*args.per_tile))
        d = final_d[ids]; h = final_h[ids]
        succ = ((d < .5) & (h < .5)).float()
        fall = torch.tensor([reason[i] in FALL for i in ids]).float()
        counts = {r: sum(reason[i] == r for i in ids) for r in TERMINATION_NAMES}
        gait = gm.finish(gm.pool([gait_env[i] for i in ids]))
        per_tile.append(dict(family=fam, tile=name, row=row, success=float(succ.mean()), final_distance=float(d.nanmean()),
                             fall=float(fall.mean()), terminations=counts, gait=gait))
        f = rows.setdefault(fam, dict(success=[], final_distance=[], fall=[]))
        f['success'] += succ.tolist(); f['final_distance'] += d.tolist(); f['fall'] += fall.tolist()
        for k, v in gait.items():
            f.setdefault(k, []).append(v)                  # family gait metric = mean of its tiles
        # best episode: a success (earliest to reach the goal) if any, else the smallest final distance
        ok = [i for i, s_ in zip(ids, succ.tolist()) if s_ > 0]
        e = (min(ok, key=lambda i: (int(first_at_goal[i]) if first_at_goal[i] >= 0 else 10**9, i)) if ok
             else min(ids, key=lambda i: (float(final_d[i]) if final_d[i] == final_d[i] else float('inf'), i)))
        best.append(dict(env=e, n=len(ids), success=bool(ok), final_distance=float(final_d[e]),
                         episode_s=float(ep_steps[e])*env.step_dt, reason=reason[e] or 'running',
                         **{f'gait_{k}': v for k, v in gm.finish(gait_env[e]).items()}))
    t_render = time.time()
    videos, video_info = {}, {}
    qpos_log = np.stack(qpos_log); alive_log = np.stack(alive_log)
    m = env.sim.mj_model
    renderer = mujoco.Renderer(m, 240, 320)
    # shadows off: OSMesa renders the ~4.7k board geoms once instead of twice (0.45 -> 0.23 s per frame)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    mjd = mujoco.MjData(m)
    pelvis = m.body('robot/pelvis').id
    cam = mujoco.MjvCamera(); cam.elevation = -35.
    for k, b in enumerate(best):
        fam, name = tiles[k][0], tiles[k][1]
        e = b['env']
        frames_q = qpos_log[alive_log[:, e], e][:args.video_frames]
        frames = []
        g = goal_pos[e]
        mjd.qpos[:] = frames_q[0] if len(frames_q) else mjd.qpos
        mujoco.mj_kinematics(m, mjd)
        start = mjd.xpos[pelvis].copy()
        # camera behind the start, looking along start -> goal (30 deg off for a 3/4 view), fixed per video
        cam.azimuth = np.degrees(np.arctan2(g[1]-start[1], g[0]-start[0]))+30.
        for j, q in enumerate(frames_q):
            mjd.qpos[:] = q
            mujoco.mj_kinematics(m, mjd)                        # poses only; no collision pass
            p = mjd.xpos[pelvis].copy()
            gap = np.linalg.norm(g[:2]-p[:2])
            cam.lookat[:] = [.5*(p[0]+g[0]), .5*(p[1]+g[1]), .5*(p[2]+g[2])]   # robot and goal in view
            cam.distance = 2.5+.9*min(gap, 6.)
            renderer.update_scene(mjd, cam)
            add_goal_marker(renderer.scene, g, goal_heading[e])
            frames.append(renderer.render().copy())
            if j % 100 == 99:
                paused += throttle(rate, baseline, args)
        if frames:
            path = out_dir/f'{pathlib.Path(checkpoint).stem}_{fam}_{name}.mp4'
            imageio.mimsave(path, frames, fps=25, macro_block_size=1)
            videos[f'{fam}/{name}'] = str(path)
            video_info[f'{fam}/{name}'] = b
    renderer.close()
    summary = {fam: {k: float(np.nanmean(v)) for k, v in vals.items()} for fam, vals in rows.items()}
    return dict(checkpoint=str(checkpoint), per_family=summary, per_tile=per_tile, videos=videos,
                video_info=video_info, eval_s=time.time()-t_eval, sim_s=t_sim, render_s=time.time()-t_render,
                paused_s=paused)


def gait_sums(env, goal_pos, g_alive, g_root, g_vel, g_feet, g_quat, g_contact):
    """Per-env gait sums (ame2_mjlab.gait_metrics) from the recorded eval steps."""
    from ame2_mjlab import gait_metrics as gm
    alive, root, vel = np.stack(g_alive), np.stack(g_root), np.stack(g_vel)
    feet, quat = np.stack(g_feet), np.stack(g_quat)                   # (T, N, 2, 3), (T, N, 4)
    contact = np.stack(g_contact)                                     # (T, N, 2, S)
    T, N, _, S = contact.shape
    contact = contact.transpose(0, 3, 1, 2).reshape(T*S, N, 2)
    height = gm.TerrainHeight(env.scene.terrain)
    ground = height(feet[..., :2])                                    # (T, N, 2)
    pitch = gm.torso_pitch(quat)
    dt = env.step_dt
    return [gm.env_sums(alive[:, e], root[:, e], vel[:, e], goal_pos[e], feet[:, e], pitch[:, e], contact[:, e],
                        ground[:, e], dt, dt/S) for e in range(N)]


def throttle(rate, baseline, args):
    """Sleep if training has slowed by more than 5 % against the idle baseline; returns seconds slept."""
    rate.sample()
    now = rate.rate(time.time()-300)
    if baseline and now is not None and now < .95*baseline:
        time.sleep(args.pause_s)
        return args.pause_s
    return 0.


def add_goal_marker(scene, goal, heading):
    """Goal drawn into the scene (visual only): a green pole with a ball on top (visible over walls
    and steps) and a green arrow 0.1 m above the goal for the target heading."""
    import mujoco
    green = np.array([.1, .85, .2, .8], np.float32)
    tip = goal+[.7*np.cos(heading), .7*np.sin(heading), .1]
    for kind, a, b in (('pole', goal, goal+[0, 0, 1.2]), ('ball', goal+[0, 0, 1.2], None), ('arrow', goal+[0, 0, .1], tip)):
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        if kind == 'ball':
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([.1, .1, .1]), a,
                                np.eye(3).flatten(), green)
        else:
            t = mujoco.mjtGeom.mjGEOM_CAPSULE if kind == 'pole' else mujoco.mjtGeom.mjGEOM_ARROW
            mujoco.mjv_initGeom(geom, t, np.zeros(3), np.zeros(3), np.zeros(9), green)
            mujoco.mjv_connector(geom, t, .03 if kind == 'pole' else .06, a, b)
        scene.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--train-log', required=True)
    ap.add_argument('--stones', default=None, choices=('hfield', 'box', 'mesh'),
                    help='default box with --terrain-profile exact; not allowed with lite')
    ap.add_argument('--terrain-profile', default='exact', choices=('exact', 'lite'),
                    help="terrain construction of the eval board (use the training run's profile)")
    ap.add_argument('--per-tile', type=int, default=8)
    ap.add_argument('--video-frames', type=int, default=401)       # the whole 16 s episode at 25 fps
    ap.add_argument('--max-steps', type=int, default=None, help='cap the episode steps (quick test)')
    ap.add_argument('--poll-s', type=float, default=60.)
    ap.add_argument('--pause-s', type=float, default=30.)
    ap.add_argument('--wandb-project', default='ame2-mjlab')
    ap.add_argument('--wandb-id', default=None, help='resume this W&B eval run (after a watcher restart)')
    ap.add_argument('--wandb-name', default=None, help='W&B eval run name (default: <run dir>_eval)')
    ap.add_argument('--wandb-group', default=None, help='W&B group (default: the run dir name)')
    ap.add_argument('--reeval-latest', action='store_true',
                    help='on start, re-run the latest already-evaluated checkpoint once (videos only to W&B)')
    ap.add_argument('--no-goal-filter', action='store_true',
                    help='draw goals from every patch, including ones centred in a hole or over void (old eval)')
    ap.add_argument('--once', default=None, help='evaluate this checkpoint once and exit (test)')
    args = ap.parse_args()
    from ame2_mjlab.cli import resolve_stones
    args.stones = resolve_stones(args.terrain_profile, args.stones, 'box')
    import torch
    torch.set_num_threads(4)
    from ame2_mjlab.cli import configure_cache
    configure_cache()
    run_dir = pathlib.Path(args.run_dir)
    out_dir = run_dir/'eval'; out_dir.mkdir(parents=True, exist_ok=True)
    done_file = out_dir/'evaluated.json'
    evaluated = json.loads(done_file.read_text()) if done_file.exists() else []
    rate = TrainingRate(args.train_log)
    env, tiles = build_env(args)
    goal_filter = {}
    if not args.no_goal_filter:
        from ame2_mjlab.eval_goals import board_mask, install_goal_filter
        mask, report = board_mask(env, tiles)
        install_goal_filter(env, mask)
        goal_filter = {f'{fam}_r{row}': n for fam, row, n, _ in report}
        print('goal filter: rejected patches per evaluated tile', json.dumps(goal_filter), flush=True)
    wb = None
    if args.wandb_project and not args.once:
        import wandb
        try:   # W&B errors are never fatal: evals still go to results.jsonl and are re-logged on restart
            wb = wandb.init(project=args.wandb_project, name=args.wandb_name or f'{run_dir.name}_eval',
                            group=args.wandb_group or run_dir.name,
                            job_type='eval', dir=str(out_dir), resume='allow', id=args.wandb_id,
                            config=dict(families=FAMILIES, rows=ROWS, per_tile=args.per_tile, stones=args.stones,
                                        terrain_profile=args.terrain_profile,
                                        goal_filter=not args.no_goal_filter, goal_filter_rejected=goal_filter))
        except Exception as exc:
            print(f'W&B init failed, continuing without W&B: {type(exc).__name__}: {exc}', flush=True)
            wb = None
    if wb is not None:
        # Re-log evals whose rows never reached W&B (an uncommitted row is lost when the process stops).
        results = out_dir/'results.jsonl'
        for line in (results.read_text().splitlines() if results.exists() else []):
            row = json.loads(line)
            if row['iteration'] >= max(wb.step, wb.starting_step):   # next step the server accepts
                print('re-logging eval', row['iteration'], flush=True)
                safe_log_eval(wb, row.pop('iteration'), row)
    print('eval watcher ready', run_dir, flush=True)
    if args.reeval_latest and not args.once:
        # One-off: re-run the latest saved checkpoint with the current eval (best-episode videos).
        ckpts = sorted(run_dir.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[1]))
        if ckpts and ckpts[-1].name in evaluated:
            ckpt = ckpts[-1]; it = int(ckpt.stem.split('_')[1])
            res = evaluate(env, tiles, ckpt, args, rate, rate.rate(time.time()-900), out_dir)
            print('REEVAL', it, json.dumps({k: v for k, v in res.items() if k != 'per_tile'}), flush=True)
            with open(out_dir/'results_reeval.jsonl', 'a') as f:
                f.write(json.dumps(dict(iteration=it, **res))+'\n')
            if wb is not None:
                # its step is already committed; W&B steps only increase, so log the videos alone
                # (no metrics, so charts get no duplicate point) at the next free step
                safe_log_eval(wb, it, res, step=max(wb.step, wb.starting_step), videos_only=True)
    while True:
        if args.once:
            pending = [pathlib.Path(args.once)]
        else:
            ckpts = sorted(run_dir.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[1]))
            pending = [p for p in ckpts if p.name not in evaluated]
        if not pending:
            rate.sample(); time.sleep(args.poll_s); continue
        ckpt = pending[0]
        time.sleep(5)                                    # let the save finish
        baseline = rate.rate(time.time()-900)
        try:
            res = evaluate(env, tiles, ckpt, args, rate, baseline, out_dir)
        except FileNotFoundError:
            # pruned by the trainer's checkpoint retention before it was evaluated: skip it
            print('SKIP (deleted before evaluation)', ckpt.name, flush=True)
            if args.once:
                return
            evaluated.append(ckpt.name)
            done_file.write_text(json.dumps(evaluated))
            continue
        it = int(ckpt.stem.split('_')[1])
        print('EVAL', it, json.dumps({k: v for k, v in res.items() if k != 'per_tile'}), flush=True)
        with open(out_dir/'results.jsonl', 'a') as f:
            f.write(json.dumps(dict(iteration=it, **res))+'\n')
        if args.once:
            return
        if wb is not None:
            safe_log_eval(wb, it, res)
        evaluated.append(ckpt.name)
        done_file.write_text(json.dumps(evaluated))


def safe_log_eval(wb, it, res, **kw):
    """log_eval, never fatal (W&B unreachable): the row stays in results.jsonl."""
    try:
        log_eval(wb, it, res, **kw)
    except Exception as exc:
        print(f'W&B log failed for eval {it}: {type(exc).__name__}: {exc}', flush=True)


def log_eval(wb, it, res, step=None, videos_only=False):
    """One W&B row per checkpoint at step = iteration. commit=True: with an explicit step, wandb.log
    otherwise holds the row until a later step is logged, so the newest eval stayed invisible (and
    was lost if the watcher stopped)."""
    import wandb
    log = {'eval/iteration': it, 'eval/eval_s': res['eval_s'], 'eval/paused_s': res['paused_s']}
    if videos_only:
        log = {'eval/video_iteration': it}
    for fam, vals in ({} if videos_only else res['per_family']).items():
        for k, v in vals.items():
            log[f'eval/{fam}/{k}'] = v
    for t in ([] if videos_only else res['per_tile']):
        for k in ('success', 'final_distance', 'fall'):
            log[f'eval_tile/{t["family"]}_{t["tile"]}/{k}'] = t[k]
        for k, v in t.get('gait', {}).items():
            log[f'eval_tile/{t["family"]}_{t["tile"]}/{k}'] = v
    for key, path in res['videos'].items():
        # caption: the media file name carries the previous step, so state the checkpoint
        b = res.get('video_info', {}).get(key)
        caption = (f'model_{it} | best of {b["n"]} | {"success" if b["success"] else "fail"} | '
                   f'final distance {b["final_distance"]:.2f} m | episode {b["episode_s"]:.1f} s'
                   + (f' | speed {b["gait_speed"]:.2f} m/s | step {b["gait_step_length"]:.2f} m' if 'gait_speed' in b else '')
                   if b
                   else f'model_{it} {key}')
        log[f'video/{key}'] = wandb.Video(path, format='mp4', caption=caption)
    wb.log(log, step=it if step is None else step, commit=True)


if __name__ == '__main__':
    main()
