"""Local CLI wrappers for the custom terrain/environment and teacher runner."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--profile', choices=('source', 'lab'), default='source')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--print-config', action='store_true')
    return p


def configure_cache():
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/ame2-mpl')
    import warp as wp
    wp.config.kernel_cache_dir = os.environ.get('AME2_WARP_CACHE', '/tmp/ame2-warp')


def smoke(profile, device, steps):
    import torch
    from .tasks.g1.env_cfg import make_env_cfg
    from .tasks.g1.environment import Ame2Env
    from .learning.models import build_models
    if not 1 <= steps <= 20:
        raise ValueError('Bounded smoke accepts 1..20 policy steps')
    cfg = make_env_cfg(profile, smoke_fixture='climb_up')
    cfg.scene.num_envs = 1
    started = time.monotonic()
    env = Ame2Env(cfg, device=device)
    try:
        obs, _ = env.reset()
        from tensordict import TensorDict
        actor, critic = build_models(516, device)
        with torch.inference_mode():
            for _ in range(steps):
                batch = TensorDict(obs, batch_size=[1])
                action = actor(batch)
                values = critic(batch)
                assert values.shape == (1, 23)
                obs, reward, terminated, timeout, extras = env.step(action)
                assert all(torch.isfinite(v).all() for v in obs.values())
                torch.testing.assert_close(extras['reward_components'].sum(-1), reward)
        evidence = dict(mode='smoke_only', fixture='one climb_up tile at difficulty .55; not the full training board',
                        environments=1, policy_steps=steps, device=device,
                        seconds=round(time.monotonic()-started, 3), observation_shapes={k: list(v.shape) for k, v in obs.items()},
                        reward_heads=23, training_updates=0)
        if str(device).startswith('cuda'):
            torch.cuda.synchronize()
            evidence['peak_torch_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
            evidence['free_total_device_bytes'] = list(torch.cuda.mem_get_info(device))
        else:
            evidence['vram'] = 'not applicable: CPU smoke'
        evidence['seconds'] = round(time.monotonic()-started, 3)
        print(json.dumps(evidence, indent=2))
    finally:
        env.close()


def set_stones(env_cfg, stones):
    """Stones as one hfield per tile (default) or exact stone geoms; the latter needs the
    reduced pair table (ame2_mjlab.static_pairs)."""
    env_cfg.scene.terrain.stones = stones
    env_cfg.ame2_static_pairs = stones != 'hfield'


TERRAIN_PROFILES = ('exact', 'lite')


def resolve_stones(profile, stones, exact_default):
    """Stones representation for a terrain profile. 'exact' keeps the caller's --stones (or its
    previous default); 'lite' always builds stones as shallow-pit hfields (TERRAIN_LITE.md)."""
    if profile == 'exact':
        return exact_default if stones is None else stones
    if profile == 'lite':
        if stones not in (None, 'hfield'):
            raise SystemExit("--terrain-profile lite builds stones as hfields; drop --stones")
        return 'hfield'
    raise SystemExit(f'unknown terrain profile {profile!r}')


def set_terrain(env_cfg, profile, stones):
    """Terrain construction only: the profile and the stones representation (resolved)."""
    set_stones(env_cfg, stones)
    env_cfg.scene.terrain.profile = profile


def tagged_name(name, profile, what):
    """Run names must state a non-default profile; untagged names are exact (all earlier runs)."""
    if profile != 'exact' and profile not in name:
        raise SystemExit(f'{what} {name!r} must contain the terrain profile {profile!r}')
    return name


def train():
    p = parser()
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--smoke-steps', type=int, default=3)
    p.add_argument('--resume', type=Path)
    p.add_argument('--log-dir', type=Path)
    p.add_argument('--micro-batches', type=int, default=1,
                   help='split each PPO minibatch into N gradient-accumulation chunks (memory only)')
    p.add_argument('--wandb-project', default=None,
                   help='also log scalars to this W&B project (uses the existing W&B login)')
    p.add_argument('--diagnostics', action='store_true',
                   help='log per-family spike/tunnelling/contact-cap counts and per-minibatch KL/LR (logging only)')
    p.add_argument('--stop-on-diagnostics', action='store_true',
                   help='stop the run at the first tunnelling event or contact-cap overflow (needs --diagnostics)')
    p.add_argument('--stop-after', type=int, default=None,
                   help='stop after N iterations (screens); max_iterations and all schedules are unchanged')
    p.add_argument('--num-envs', type=int, default=None,
                   help='resource override of the profile env count (docs/parity.md)')
    p.add_argument('--max-iterations', type=int, default=None,
                   help='explicit training-horizon experiment; differs from the faithful 5000-update baseline')
    p.add_argument('--save-interval', type=int, default=None,
                   help='resource override of the checkpoint cadence (profile default unchanged)')
    p.add_argument('--board-cols', type=int, default=None,
                   help='resource setting: number of terrain columns (column realizations of the same family '
                        'distribution; default 60 as in the source; docs/parity.md)')
    p.add_argument('--continue-run', action='store_true',
                   help='with --resume: continue the stopped run (restore LR scalar, entropy coefficient, schedule '
                        'step counter and, if saved, terrain ladder) instead of the source resume (docs/parity.md); '
                        '--max-iterations is then the total, and training stops there')
    p.add_argument('--max-init-terrain-level', type=int, default=None,
                   help='initial terrain level range 0..N (default 5 as in the source)')
    p.add_argument('--wandb-name', default=None, help='W&B run name (default: the log dir name)')
    p.add_argument('--wandb-group', default=None, help='W&B group (default: the log dir name)')
    p.add_argument('--wandb-id', default=None, help='W&B run id to resume (default: a new run)')
    p.add_argument('--stones', choices=('hfield', 'box', 'mesh'), default=None,
                   help='stones terrain representation (simulator adaptation; see docs/parity.md); '
                        'default hfield with --terrain-profile exact, not allowed with lite')
    p.add_argument('--amp', action='store_true',
                   help='add the terrain-conditioned AMP style reward (learning/cond_amp.py, docs/amp.md)')
    p.add_argument('--amp-style-weight', type=float, default=None, help='style weight (default CondAmpCfg)')
    p.add_argument('--amp-data-dir', default=None, help='grouped motion data folder (default CondAmpCfg; read only)')
    p.add_argument('--amp-style-gate', choices=('none', 'progress'), default=None,
                   help='progress: pay style only while the episode minimum goal distance fell >= 0.02 m in the '
                        'last 1 s, or within 0.5 m of the goal (cond_amp.ProgressGate; default none)')
    p.add_argument('--amp-terrain-routing', choices=('column', 'local'), default=None,
                   help='terrain group from the board column (default) or the height scan under/ahead of the '
                        'robot (cond_amp.local_terrain_group)')
    p.add_argument('--amp-drop-broken-stairs', action='store_true',
                   help='leave out the 6 broken stairs_up clips (cond_amp.BROKEN_STAIRS_UP_CLIPS and mirrors)')
    p.add_argument('--foot-clearance-weight', type=float, default=None,
                   help='add the AR025 swing foot-clearance penalty with this (negative) weight '
                        '(mdp/clearance.py; not AME-2; default off)')
    p.add_argument('--terrain-profile', choices=TERRAIN_PROFILES, default='exact',
                   help='exact: the native board (default, unchanged); lite: stones as shallow-pit hfields, '
                        'all else identical (TERRAIN_LITE.md). Terrain construction only.')
    args = p.parse_args()
    args.stones = resolve_stones(args.terrain_profile, args.stones, 'hfield')
    from .tasks.g1.rl_cfg import run_config, LAB_ENV_COUNT_STATUS
    run = run_config(args.profile)
    if args.num_envs is not None or args.max_iterations is not None or args.save_interval is not None:
        from dataclasses import replace as _replace
        run = _replace(run, num_envs=args.num_envs or run.num_envs,
                       max_iterations=args.max_iterations or run.max_iterations,
                       save_interval=args.save_interval or run.save_interval)
    if args.print_config:
        print(json.dumps(dict(profile=args.profile, run=run.to_dict(),
                              lab_env_count_status=LAB_ENV_COUNT_STATUS,
                              terrain_board=dict(rows=10, columns=args.board_cols or 60, tile_size=[12, 12],
                                                 profile=args.terrain_profile, stones=args.stones)), indent=2))
        return
    configure_cache()
    if args.smoke:
        smoke(args.profile, args.device, args.smoke_steps)
        return
    from .tasks.g1.env_cfg import make_env_cfg
    from .tasks.g1.environment import Ame2Env
    from .learning.runner import TeacherRunner
    from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
    env_cfg = make_env_cfg(args.profile)
    env_cfg.scene.num_envs = run.num_envs
    set_terrain(env_cfg, args.terrain_profile, args.stones)
    if args.board_cols is not None:
        env_cfg.scene.terrain.source_cfg.num_cols = args.board_cols
    if args.max_init_terrain_level is not None:
        env_cfg.scene.terrain.max_init_terrain_level = args.max_init_terrain_level
    if args.continue_run and not args.resume:
        raise SystemExit('--continue-run needs --resume')
    log_dir = args.log_dir or Path('logs/ame2')/f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.terrain_profile}"
    tagged_name(log_dir.name, args.terrain_profile, '--log-dir')
    if args.wandb_name:
        tagged_name(args.wandb_name, args.terrain_profile, '--wandb-name')
    env = RslRlVecEnvWrapper(Ame2Env(env_cfg, device=args.device), clip_actions=100.)
    try:
        amp_cfg = None
        if args.amp:
            from .learning.cond_amp import CondAmpCfg
            from dataclasses import replace as _replace
            amp_cfg = CondAmpCfg()
            if args.amp_style_weight is not None:
                amp_cfg = _replace(amp_cfg, style_weight=args.amp_style_weight)
            if args.amp_data_dir is not None:
                amp_cfg = _replace(amp_cfg, data_dir=args.amp_data_dir)
            if args.amp_style_gate is not None:
                amp_cfg = _replace(amp_cfg, style_gate=args.amp_style_gate)
            if args.amp_terrain_routing is not None:
                amp_cfg = _replace(amp_cfg, terrain_routing=args.amp_terrain_routing)
            if args.amp_drop_broken_stairs:
                from .learning.cond_amp import BROKEN_STAIRS_UP_CLIPS
                amp_cfg = _replace(amp_cfg, exclude_clips=BROKEN_STAIRS_UP_CLIPS)
        elif (args.amp_style_weight is not None or args.amp_data_dir is not None or args.amp_style_gate is not None
              or args.amp_terrain_routing is not None or args.amp_drop_broken_stairs):
            raise SystemExit('--amp-style-weight / --amp-data-dir / --amp-style-gate / --amp-terrain-routing / '
                             '--amp-drop-broken-stairs need --amp')
        if args.foot_clearance_weight is not None and args.foot_clearance_weight > 0:
            raise SystemExit('--foot-clearance-weight is a penalty weight: pass a value <= 0')
        runner = TeacherRunner(env, run.to_dict(), str(log_dir), args.device, wandb_project=args.wandb_project,
                               micro_batches=args.micro_batches, diagnostics=args.diagnostics,
                               stop_on_diagnostics=args.stop_on_diagnostics, stop_after=args.stop_after,
                               amp_cfg=amp_cfg, foot_clearance_weight=args.foot_clearance_weight)
        runner.wandb_name, runner.wandb_group, runner.wandb_id = args.wandb_name, args.wandb_group, args.wandb_id
        runner.run_info = dict(terrain_profile=args.terrain_profile, stones=args.stones,
                               board_cols=args.board_cols or 60, num_envs=run.num_envs)
        if args.resume: runner.load(args.resume, continue_run=args.continue_run)
        # --continue-run: --max-iterations is the run's total (it also sets the resource scaling), so train
        # only the remaining iterations; otherwise (source resume semantics) train max_iterations more.
        todo = run.max_iterations-runner.current_learning_iteration if args.continue_run else run.max_iterations
        if todo <= 0:
            raise SystemExit(f'nothing to do: checkpoint at {runner.current_learning_iteration} >= {run.max_iterations}')
        runner.learn(todo, init_at_random_ep_len=True)
    finally:
        env.close()


def play():
    p = parser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--steps', type=int, default=800)
    p.add_argument('--export', type=Path)
    args = p.parse_args()
    configure_cache()
    from .tasks.g1.rl_cfg import run_config
    from .tasks.g1.env_cfg import make_env_cfg
    from .tasks.g1.environment import Ame2Env
    from .learning.runner import TeacherRunner
    from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
    import torch
    env = RslRlVecEnvWrapper(Ame2Env(make_env_cfg(args.profile, play=True), device=args.device), clip_actions=100.)
    try:
        runner = TeacherRunner(env, run_config(args.profile).to_dict(), device=args.device)
        runner.load(args.checkpoint)
        if args.export:
            args.export.parent.mkdir(parents=True, exist_ok=True)
            runner.export(args.export)
        policy = runner.get_inference_policy()
        obs = env.get_observations()
        with torch.inference_mode():
            for _ in range(args.steps):
                obs, _, _, _ = env.step(policy(obs))
    finally:
        env.close()
