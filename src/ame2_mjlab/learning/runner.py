# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Local teacher runner; checkpoints/logs are runtime artifacts only."""
from dataclasses import asdict
import json
import time
from pathlib import Path
import torch
from .models import build_models
from .ppo import PPO, PPOCfg
from .storage import RolloutStorage
from ame2_mjlab.mdp.rewards import REWARD_NAMES
from ame2_mjlab.mdp.symmetry import CriticReflection
from ame2_mjlab.tasks.g1.robot import nominal_layout

SOURCE_HASHES = dict(ame2='34b6fe9eae6ff2c599ca6ecffa24c76e9bce8148',
                     mjlab='898a700514f8d3c92146ec158190e6f2e4d8c11a',
                     mujoco_warp='88b55fc2696960b927bc12584994bb8412b36558',
                     isaac_fixture='a859a5f9d29c3afcfe05f77735e3aaf167c0894e')


def checkpoint_metadata(layout, reward_names=REWARD_NAMES, optimizer='Muon'):
    return dict(reward_names=list(reward_names), joint_names=list(layout.joint_names),
                body_names=list(layout.body_names), contact_names=list(layout.contact_names),
                source_hashes=SOURCE_HASHES, optimizer=optimizer, precision='fp32')


def rng_state():
    import random
    import numpy as np
    out = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        out['cuda'] = torch.cuda.get_rng_state_all()
    return out


def set_rng_state(state):
    import random
    import numpy as np
    torch.set_rng_state(state['torch'].cpu())
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


KEEP_FREE_BYTES = 15*1024**3


def prune_checkpoints(log_dir, keep_free=KEEP_FREE_BYTES, free_bytes=None):
    """Keep every model_<n>.pt with n % 1000 == 0, the two most recent checkpoints and every emergency
    checkpoint; delete the other regular ones. If free space is still below ``keep_free``, delete the
    oldest non-1000 checkpoints (emergency ones included), never the two most recent. Returns deleted names."""
    import re
    import shutil
    log_dir = Path(log_dir)
    files = []
    for f in log_dir.iterdir():
        m = re.fullmatch(r'(model|emergency)_(\d+)\.pt', f.name)
        if m:
            files.append((int(m.group(2)), f.stat().st_mtime, m.group(1), f))
    files.sort()
    recent = {f for *_, f in files[-2:]}
    keep = lambda it, kind, f: f in recent or kind == 'emergency' or it % 1000 == 0  # noqa: E731
    deleted = []
    for it, _, kind, f in files:
        if not keep(it, kind, f):
            f.unlink(); deleted.append(f.name)
    get_free = free_bytes or (lambda: shutil.disk_usage(log_dir).free)      # callable (tests pass a fake)
    candidates = [f for it, _, kind, f in files
                  if f.name not in deleted and f not in recent and not (kind == 'model' and it % 1000 == 0)]
    for f in candidates:                           # oldest first
        if get_free() >= keep_free:
            break
        f.unlink(); deleted.append(f.name)
    for name in deleted:
        print(f'PRUNE deleted {log_dir/name}', flush=True)
    return deleted


class TeacherRunner:
    wandb_project = None    # optional W&B project (scalars only)
    wandb_run = None
    diagnostics = None      # logging only (ame2_mjlab.diagnostics)
    stop_on_diagnostics = False
    stop_after = None
    wandb_name = None       # W&B run name / group / id overrides (default: the log dir name, new id)
    wandb_group = None
    wandb_id = None
    run_info = None         # logging only: run settings (terrain profile, ...) for run_metadata.json and W&B config
    amp = None              # optional terrain-conditioned AMP (learning/cond_amp.py)
    clearance = None        # optional swing foot-clearance penalty (mdp/clearance.py)

    def __init__(self, env, train_cfg, log_dir=None, device='cpu', wandb_project=None, micro_batches=1,
                 diagnostics=False, stop_on_diagnostics=False, stop_after=None, amp_cfg=None,
                 foot_clearance_weight=None):
        self.env, self.cfg, self.device = env, train_cfg, device
        self.wandb_project = wandb_project
        self.wandb_run = None
        self.log_dir = Path(log_dir) if log_dir else None
        self.layout = nominal_layout()
        raw = getattr(env, 'unwrapped', env)
        names = tuple(raw.reward_manager.active_terms)
        if names != REWARD_NAMES:
            raise ValueError('Expected the exact 23-term teacher reward order')
        # Optional terrain-conditioned AMP (learning/cond_amp.py): one extra reward component and value
        # head after the 23 AME-2 terms; the env, its rewards and observations are unchanged.
        # Optional foot-clearance penalty (mdp/clearance.py): one more component, before amp_style.
        self.amp = None
        if foot_clearance_weight is not None:
            from ame2_mjlab.mdp.clearance import CLEARANCE_NAME
            names = names+(CLEARANCE_NAME,)
            train_cfg = dict(train_cfg, reward_heads=len(names), foot_clearance_weight=float(foot_clearance_weight))
            self.cfg = train_cfg
        if amp_cfg is not None:
            from .cond_amp import CondAmp, STYLE_NAME
            names = names+(STYLE_NAME,)
            train_cfg = dict(train_cfg, reward_heads=len(names), amp=amp_cfg.to_dict())
            self.cfg = train_cfg
        self.reward_names = names
        self.metadata = checkpoint_metadata(self.layout, names, train_cfg.get('algorithm', {}).get('optimizer', 'Muon'))
        actor, critic = build_models(self.layout.critic_dim, device, extra_value_heads=len(names)-23)
        obs = env.get_observations().to(device)
        self.storage = RolloutStorage(train_cfg['num_steps_per_env'], obs, names)
        if foot_clearance_weight is not None:
            from ame2_mjlab.mdp.clearance import FootClearance
            self.clearance = FootClearance(env, foot_clearance_weight)
        if amp_cfg is not None:
            self.amp = CondAmp(env, amp_cfg, train_cfg['num_steps_per_env'], device)
            print('AMP motion data minutes per group:', json.dumps(self.amp.motion.minutes()), flush=True)
            if self.amp.motion.excluded:
                print('AMP clips excluded:', ', '.join(self.amp.motion.excluded), flush=True)
        algorithm_cfg = PPOCfg(**train_cfg['algorithm']) if 'algorithm' in train_cfg else PPOCfg()
        # Resource scaling (docs/parity.md): entropy decay per update scaled to the run's horizon.
        from ame2_mjlab.resource_scaling import scaled_algorithm_cfg
        algorithm_cfg = scaled_algorithm_cfg(algorithm_cfg, train_cfg.get('max_iterations', 5000))
        from ame2_mjlab.resource_scaling import schedule_steps
        self.resource_scaling = dict(ent_coef_decay=algorithm_cfg.ent_coef_decay,
                                     schedule_steps=schedule_steps(train_cfg.get('max_iterations', 5000),
                                                                   train_cfg.get('num_steps_per_env', 24)))
        if hasattr(raw, 'cfg'):
            raw.ame2_schedule_steps = self.resource_scaling['schedule_steps']   # read by mdp.curriculums
        self.alg = PPO(actor, critic, self.storage, CriticReflection(self.layout), algorithm_cfg)
        self.alg.micro_batches = micro_batches   # memory only; same gradients (see PPO._update_chunked)
        self.current_learning_iteration = 0
        self.writer = None
        # Logging only (no effect on learning): see ame2_mjlab.diagnostics.
        self.diagnostics = None
        self.stop_on_diagnostics = stop_on_diagnostics
        self.stop_after = stop_after       # stop the loop after this many iterations (screens); schedules unchanged
        if diagnostics:
            from ame2_mjlab.diagnostics import EnvProbe, TrainingDiagnostics
            from ame2_mjlab.hfield_contacts import current_hfield_contact_cap
            raw.ame2_probe = EnvProbe(raw)
            self.diagnostics = TrainingDiagnostics(env, current_hfield_contact_cap(), REWARD_NAMES)
            from ame2_mjlab.diagnostics import TunnelStopRule
            self.tunnel_rule = TunnelStopRule()

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if init_at_random_ep_len:
            raw = getattr(self.env, 'unwrapped', self.env)
            raw.episode_length_buf[:] = torch.randint_like(raw.episode_length_buf, high=raw.max_episode_length)
        if self.log_dir:
            from torch.utils.tensorboard import SummaryWriter
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(str(self.log_dir))
            run_info = dict(run=self.run_info) if self.run_info else {}
            # a continued run keeps the original metadata file and writes its own next to it
            meta_name = ('run_metadata.json' if not (self.log_dir/'run_metadata.json').exists()
                         else f'run_metadata_resume{self.current_learning_iteration}.json')
            (self.log_dir/meta_name).write_text(json.dumps(dict(config=self.cfg, resource_scaling=self.resource_scaling,
                                                                         **run_info, **self.metadata), indent=2))
            if self.wandb_project and self.wandb_run is None:
                # Scalars only (no media). Credentials come from the user's W&B login; never printed here.
                import wandb
                # group = run name, so the CPU eval watcher's run sits in the same W&B group
                # W&B errors are never fatal (logging only): an unreachable server at start means no W&B run,
                # TensorBoard and the log file continue unchanged.
                try:
                    self.wandb_run = wandb.init(project=self.wandb_project, name=self.wandb_name or self.log_dir.name,
                                                dir=str(self.log_dir), group=self.wandb_group or self.log_dir.name,
                                                id=self.wandb_id,
                                                config=dict(config=self.cfg, resource_scaling=self.resource_scaling,
                                                            **run_info, **self.metadata), resume='allow')
                except Exception as exc:
                    print(f'W&B init failed, continuing without W&B: {type(exc).__name__}: {exc}', flush=True)
                    self.wandb_run = None
        self.alg.actor.train(); self.alg.critic.train()
        obs = self.env.get_observations().to(self.device)
        start = self.current_learning_iteration
        end = self.current_learning_iteration+num_learning_iterations
        num_envs = self.storage.num_envs
        ep_len = torch.zeros(num_envs, device=self.device)
        ep_ret = torch.zeros(num_envs, device=self.device)
        self._phase = 'rollout'
        try:
            for iteration in range(self.current_learning_iteration, end):
                self._phase = 'rollout'
                episode_logs = {}
                done_len, done_ret = [], []
                t_start = self._sync_time()
                with torch.inference_mode():
                    for _ in range(self.cfg['num_steps_per_env']):
                        if self.amp is not None:
                            self.amp.pre_step()
                        actions = self.alg.act(obs)
                        next_obs, rewards, dones, extras = self.env.step(actions)
                        if self.clearance is not None:
                            rewards, extras = self.add_component(rewards, extras, self.clearance.component(dones))
                        if self.amp is not None:
                            rewards, extras = self.add_style(rewards, dones, extras)
                        for key, value in extras.get('log', {}).items():
                            value = value.float().mean().item() if isinstance(value, torch.Tensor) else float(value)
                            episode_logs.setdefault(key, []).append(value)
                        if not torch.isfinite(rewards).all() or not all(torch.isfinite(v).all() for v in next_obs.values()):
                            raise FloatingPointError('Non-finite environment transition')
                        self.alg.process_step(rewards.to(self.device), dones.to(self.device),
                            {**extras, 'reward_components': extras['reward_components'].to(self.device),
                             'time_outs': extras['time_outs'].to(self.device)})
                        obs = next_obs.to(self.device)
                        if self.diagnostics is not None:
                            self.diagnostics.step(extras, dones)
                        ep_len += 1; ep_ret += rewards.to(self.device)
                        done = dones.to(self.device).bool()
                        if done.any():
                            done_len.append(ep_len[done].clone()); done_ret.append(ep_ret[done].clone())
                            ep_len[done] = 0; ep_ret[done] = 0
                    self.storage.compute_returns(self.alg.critic(obs))
                t_rollout = self._sync_time()
                self._phase = 'update'          # parameters may be partially updated until 'logging'
                metrics = self.alg.update()
                amp_scalars = self.amp.update() if self.amp is not None else {}
                if self.clearance is not None:
                    amp_scalars.update(self.clearance.scalars())
                self.check_finite_parameters()
                t_update = self._sync_time()
                if str(self.device).startswith('cuda'):
                    # Return the update's cached blocks: the simulator (Warp) allocates outside PyTorch.
                    torch.cuda.empty_cache()
                self.current_learning_iteration = iteration+1
                self._phase = 'logging'
                scalars = {key: sum(values)/len(values) for key, values in episode_logs.items()}
                scalars.update({'Loss/'+key: value for key, value in metrics.items()})
                scalars['PPO/entropy_coef'] = self.alg.entropy_coef
                scalars['PPO/learning_rate'] = self.alg.learning_rate
                scalars['Policy/mean_noise_std'] = self.action_std()
                # Timing (logging only): rollout = env steps + acting + returns; update = PPO update.
                scalars['Perf/rollout_s'] = t_rollout-t_start
                scalars['Perf/update_s'] = t_update-t_rollout
                scalars['Perf/iteration_s'] = time.perf_counter()-t_start
                scalars.update(self.minibatch_scalars())
                scalars.update(amp_scalars)
                if self.diagnostics is not None:
                    scalars.update(self.diagnostics.finish_iteration())
                if done_len:
                    scalars['Train/mean_episode_length'] = torch.cat(done_len).float().mean().item()
                    scalars['Train/mean_episode_return'] = torch.cat(done_ret).float().mean().item()
                if self.writer:
                    for key, value in scalars.items():
                        self.writer.add_scalar(key, value, iteration+1)
                if self.wandb_run is not None:
                    try:
                        self.wandb_run.log(scalars, step=iteration+1)
                    except Exception as exc:     # logging only; training continues
                        print(f'W&B log failed at iteration {iteration+1}: {type(exc).__name__}: {exc}', flush=True)
                if self.log_dir and (iteration+1)%self.cfg['save_interval'] == 0:
                    self.save(self.log_dir/f'model_{iteration+1}.pt')
                    prune_checkpoints(self.log_dir)
                if self.log_dir:
                    with open(self.log_dir/'minibatch_kl_lr.jsonl', 'a') as f:
                        f.write(json.dumps(dict(iteration=iteration+1, kl=[k for k, _ in self.alg.minibatch_log],
                                                lr=[l for _, l in self.alg.minibatch_log]))+'\n')
                print(f"iteration {iteration+1} return {scalars.get('Train/mean_episode_return', float('nan')):.2f} "
                      f"lr {self.alg.learning_rate:.2e} kl_mean {scalars['PPO_minibatch/kl_mean']:.4f} "
                      + (f"spikes {scalars['Diag/all/spike_episodes']} tunnel_eps {scalars['Diag/all/tunnel_episodes']} "
                         f"tunnel_steps {scalars['Diag/all/tunnel_steps']} overflow {scalars['Diag/all/overflow_lines']}"
                         if self.diagnostics is not None else '')
                      + f" rollout_s {scalars['Perf/rollout_s']:.2f} update_s {scalars['Perf/update_s']:.2f}", flush=True)
                if self.diagnostics is not None:
                    self.log_tunnel_events(iteration+1)
                if self.amp is not None and self.log_dir:
                    self.log_amp_csv(iteration+1, amp_scalars)
                if self.diagnostics is not None and self.stop_on_diagnostics:
                    # Monitoring only. Contact-cap overflow: any line stops. Tunnelling: see TunnelStopRule.
                    if scalars['Diag/all/overflow_lines']:
                        raise RuntimeError(f'Stop rule: contact-cap overflow at iteration {iteration+1}: '
                                           f'{scalars["Diag/all/overflow_lines"]} lines')
                    reason = self.tunnel_rule.update(iteration+1, self.diagnostics.last_deep_stop)
                    if reason:
                        raise RuntimeError(f'Stop rule: {reason}; totals {self.diagnostics.totals}')
                if self.stop_after is not None and iteration+1-start >= self.stop_after:
                    break
            if self.log_dir:
                self.save(self.log_dir/f'model_{self.current_learning_iteration}.pt')
                prune_checkpoints(self.log_dir)
        except FloatingPointError:
            # NaN/inf: never save the (possibly) corrupted state; resume from the last regular checkpoint
            raise
        except Exception as exc:
            if self.log_dir:
                self.save_emergency(exc)
            raise
        finally:
            if self.writer: self.writer.close()
            if self.wandb_run is not None:
                try:
                    self.wandb_run.finish()
                except Exception as exc:
                    print(f'W&B finish failed: {type(exc).__name__}: {exc}', flush=True)
                self.wandb_run = None

    def add_style(self, rewards, dones, extras):
        """Append the AMP style component (after the 23 AME-2 components) and add it to the scalar reward."""
        style = self.amp.post_step(dones)
        return self.add_component(rewards, extras, self.amp.component(style))

    def add_component(self, rewards, extras, comp):
        """Append one extra reward component (``[B]``, already weighted and dt-scaled) and add it to the
        scalar reward."""
        comp = comp.to(extras['reward_components'].device)
        extras = dict(extras, reward_components=torch.cat([extras['reward_components'], comp[:, None]], -1),
                      reward_names=self.reward_names)
        return rewards+comp.to(rewards.device), extras

    TUNNEL_CSV_FIELDS = ('iteration', 'step', 'env', 'body', 'family', 'column', 'level', 'depth', 'speed', 'vz',
                         'geom', 'first_in_episode')

    def log_tunnel_events(self, iteration):
        """Every tunnelling detection -> one tunnelling.csv row; one log line per counted event (first
        detection of an (env, body, episode)). Logging only."""
        for ev in self.diagnostics.last_events:
            print(f"TUNNEL iteration {iteration} step {ev['step']} env {ev['env']} family {ev['family']} "
                  f"column {ev['column']} level {ev['level']} body {ev['body']} depth {ev['depth']:.4f} m "
                  f"speed {ev['speed']:.2f} m/s vz {ev['vz']:.2f} m/s geom {ev['geom']}", flush=True)
        dets = self.diagnostics.last_detections
        if self.log_dir and dets:
            import csv
            path = self.log_dir/'tunnelling.csv'
            new = not path.exists()
            with open(path, 'a', newline='') as f:
                w = csv.DictWriter(f, self.TUNNEL_CSV_FIELDS, extrasaction='ignore')
                if new:
                    w.writeheader()
                for ev in dets:
                    w.writerow(dict(ev, iteration=iteration, depth=round(ev['depth'], 5), speed=round(ev['speed'], 4),
                                    vz=round(ev['vz'], 4)))

    def log_amp_csv(self, iteration, amp_scalars):
        """Diagnostics only: slow_forward samples that barely move (marching in place), see CondAmp."""
        keys = ('AMP/slow_forward_still_share', 'AMP/slow_forward_still_style', 'AMP/slow_forward_style')
        path = self.log_dir/'amp_slow_forward.csv'
        new = not path.exists()
        with open(path, 'a') as f:
            if new:
                f.write('iteration,still_share,still_style,slow_forward_style\n')
            f.write(','.join([str(iteration)]+[f"{amp_scalars.get(k, float('nan')):.5f}" for k in keys])+'\n')

    def check_finite_parameters(self):
        modules = [self.alg.actor, self.alg.critic]+([self.amp.discriminator] if self.amp is not None else [])
        for m in modules:
            for name, p in m.named_parameters():
                if not torch.isfinite(p).all():
                    raise FloatingPointError(f'Non-finite parameter after update: {type(m).__name__}.{name}')

    def save_emergency(self, exc):
        """Stop rule or exception (not NaN/inf): save the state before exiting. 'phase' says where it
        happened: 'update' means the parameters may be partially updated (the supervisor skips those)."""
        path = self.log_dir/f'emergency_{self.current_learning_iteration}.pt'
        try:
            self.save(path, emergency=dict(reason=f'{type(exc).__name__}: {exc}'[:1000],
                                           phase=getattr(self, '_phase', 'unknown'), time=time.time()))
            print(f'EMERGENCY checkpoint {path} (phase {getattr(self, "_phase", "unknown")})', flush=True)
            prune_checkpoints(self.log_dir)
        except Exception as save_exc:
            print(f'EMERGENCY checkpoint failed: {type(save_exc).__name__}: {save_exc}', flush=True)

    def env_state(self):
        """Simulator-side training state that a continued run needs (not in the source's checkpoints)."""
        env = getattr(self, 'env', None)
        raw = getattr(env, 'unwrapped', env)
        if raw is None or not hasattr(raw, 'scene'):
            return None
        state = dict(common_step_counter=int(raw.common_step_counter),
                     terrain_levels=raw.scene.terrain.terrain_levels.detach().cpu())
        if hasattr(raw, 'ame2_ladder'):
            state['success_ema'] = raw.ame2_ladder.success_ema.detach().cpu()
        return state

    def continue_run(self, state):
        """Continue a stopped run instead of the source's resume semantics (docs/parity.md): restore the
        adaptive-LR scalar and entropy coefficient, the env step counter that drives the schedules, and
        (when the checkpoint has them) the terrain ladder levels and success EMA."""
        algorithm = state['algorithm']
        self.alg.learning_rate = algorithm['learning_rate']
        for group in self.alg.optimizer.param_groups:
            group['lr'] = self.alg.learning_rate
        self.alg.entropy_coef = algorithm['entropy_coef']
        raw = getattr(self.env, 'unwrapped', self.env)
        env_state = state.get('env_state')
        raw.common_step_counter = (env_state['common_step_counter'] if env_state else
                                   state['iteration']*self.cfg['num_steps_per_env'])
        if getattr(raw.cfg, 'ame2_schedules', True):
            from ame2_mjlab.mdp.curriculums import schedule
            raw.ame2_schedule = schedule(raw.common_step_counter, getattr(raw, 'ame2_schedule_steps', 24*2000))
            raw.command_manager.get_term('base_pose').cone_degrees = raw.ame2_schedule['cone_degrees']
        restored = ['learning_rate', 'entropy_coef', 'common_step_counter']
        if env_state:
            terrain = raw.scene.terrain
            terrain.terrain_levels[:] = env_state['terrain_levels'].to(terrain.terrain_levels.device)
            terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
            if 'success_ema' in env_state:
                from ame2_mjlab.mdp.curriculums import TerrainLadder
                raw.ame2_ladder = TerrainLadder(raw.num_envs, raw.device)
                raw.ame2_ladder.success_ema[:] = env_state['success_ema'].to(raw.device)
            restored += list(env_state)
        if 'rng' in state:
            set_rng_state(state['rng'])
            restored.append('rng')
        if self.amp is not None and 'amp' in state:
            restored += [k for k in ('discriminator', 'normalizer', 'optimizer', 'generator', 'replay_buffer')
                         if k in state['amp']]
        print(f'continue_run: restored {restored}: lr {self.alg.learning_rate:.3e} entropy_coef '
              f'{self.alg.entropy_coef:.6f} common_step_counter {raw.common_step_counter}', flush=True)

    def _sync_time(self):
        if str(self.device).startswith('cuda'):
            torch.cuda.synchronize()
        return time.perf_counter()

    def minibatch_scalars(self):
        log = self.alg.minibatch_log
        if not log:
            return {}
        kl = [k for k, _ in log]; lr = [l for _, l in log]
        floor = 1e-5    # adaptive_lr's lower clamp
        out = {f'PPO_minibatch/kl_{i:02d}': v for i, v in enumerate(kl)}
        out.update({f'PPO_minibatch/lr_{i:02d}': v for i, v in enumerate(lr)})
        out.update({'PPO_minibatch/kl_mean': sum(kl)/len(kl), 'PPO_minibatch/kl_max': max(kl),
                    'PPO_minibatch/lr_min': min(lr), 'PPO_minibatch/lr_max': max(lr),
                    'PPO_minibatch/lr_at_floor_fraction': sum(l <= floor*(1+1e-6) for l in lr)/len(lr)})
        return out

    def action_std(self):
        actor = self.alg.actor
        if hasattr(actor, 'std'):
            return actor.std.detach().mean().item()
        if hasattr(actor, 'log_std'):
            return actor.log_std.detach().exp().mean().item()
        for module in actor.modules():
            if hasattr(module, 'std') and isinstance(module.std, torch.nn.Parameter):
                return module.std.detach().mean().item()
            if hasattr(module, 'log_std') and isinstance(module.log_std, torch.nn.Parameter):
                return module.log_std.detach().exp().mean().item()
        return float('nan')

    def save(self, path, emergency=None):
        state = dict(algorithm=self.alg.state_dict(), metadata=self.metadata,
                     iteration=self.current_learning_iteration, env_state=self.env_state(), rng=rng_state())
        if emergency is not None:
            state['emergency'] = emergency
        if self.amp is not None:
            state['amp'] = self.amp.state_dict()
        torch.save(state, path)

    def load(self, path, continue_run=False, **kwargs):
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state['metadata'] != self.metadata:
            raise ValueError('Checkpoint reward/body/joint/source metadata mismatch')
        self.alg.load_state_dict(state['algorithm'])
        if self.amp is not None and 'amp' in state:
            self.amp.load_state_dict(state['amp'])
        self.current_learning_iteration = state['iteration']
        if continue_run:
            self.continue_run(state)
        return self.metadata

    def load_policy(self, path):
        """Actor weights only (evaluation): accepts a checkpoint whose reward names are this runner's
        followed by extra terms (an AMP run's amp_style); everything else in the metadata must match."""
        state = torch.load(path, map_location=self.device, weights_only=False)
        meta, mine = dict(state['metadata']), dict(self.metadata)
        names, own = meta.pop('reward_names'), mine.pop('reward_names')
        if meta != mine or names[:len(own)] != own:
            raise ValueError('Checkpoint body/joint/source metadata or AME-2 reward order mismatch')
        self.alg.actor.load_state_dict(state['algorithm']['actor'])
        self.current_learning_iteration = state['iteration']
        return state['metadata']

    def get_inference_policy(self, device=None):
        actor = self.alg.actor.to(device or self.device).eval()
        return actor

    def export(self, path):
        path = Path(path)
        torch.jit.script(self.alg.actor.as_jit().cpu().eval()).save(str(path))
        path.with_suffix('.json').write_text(json.dumps(self.metadata, indent=2))
