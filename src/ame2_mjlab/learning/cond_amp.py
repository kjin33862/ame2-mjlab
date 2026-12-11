"""Terrain-conditioned AMP (CondAMP-H) as one additive style reward term on top of AME-2.

Ported from ame_mjlab branch ``condamp-h`` (``src/ame/amp.py``, ``src/ame/cond_amp.py``,
``src/ame/cond_amp_rules.py``; task ``...-AMPv2-Product-AR025-CondAMP-H-KIT32``) and, for the
measured-velocity routing a goal-reaching task needs, branch ``condamp-h-goal``
(``src/ame/goal_cond_amp.py``). Those reimplement AMP_mjlab (github.com/ccrpRepo/AMP_mjlab); no
file of that repository is copied.

Same as CondAMP-H:

* AMP observation of 13 bodies relative to ``torso_link`` (195 dims per frame; a transition is two
  consecutive 50 Hz policy frames).
* One discriminator ``D(norm(s), norm(s'), c)``: MLP 1024-512-256 ReLU + linear head, input the
  normalised transition plus a multi-hot group mask ``c`` over the 10 CondAMP-H groups (7 motion
  groups + stairs_up / stairs_down / gap). LSGAN loss 0.5 (MSE(D_e, 1) + MSE(D_p, -1)) + gradient
  penalty 10 |dD/d(s, s')|^2 on the unnormalised expert pairs (mask fixed). AMPv2 schedule: its own
  Adam, fixed lr 1e-3, weight decay 1e-3 trunk / 1e-1 head, 5 x 4 = 20 steps per iteration of
  N T / 4 transitions; running-mean/var normaliser updated after every step with that step's policy
  and expert states.
* Replay buffer of 100k policy transitions (with their masks), uniform sampling.
* Expert pairs: per policy sample, one of its mask's groups uniformly, then a window of that group
  uniformly; the expert half carries the policy sample's mask.
* r_style = max(0, 1 - (D - 1)^2 / 4) in [0, 1]; at a terminal step the "next" frame is the
  pre-step frame (the env has already reset).
* Data: the CondAMP-H-KIT32 folder (~/ref/amp_groups_kit32: CondAMP-H's groups plus the 32
  foot-locked KIT step_over_gap clips and their mirrors, labelled gap). Read only, never committed.

Changed for AME-2 (goal reaching, no velocity command):

* Motion group: from the robot's own pelvis velocity (vx, vy in the heading frame, yaw rate),
  averaged over the last 0.5 s (fewer frames after a reset), through CondAMP-H's thresholds
  (:func:`command_group`). Expert windows are relabelled at load time with the same trailing mean and
  thresholds (condamp-h-goal's rule); windows stored with a terrain group keep it. Policy samples
  only: the standing group needs the goal within 0.5 m (d_xy < 0.5, AME-2's stand-at-goal radius);
  farther out a would-be standing sample is routed to slow_forward (:data:`STANDING_GOAL_RADIUS`).
* Terrain group from the env's board column family: stair_up -> stairs_up, stair_down ->
  stairs_down, stones and gap -> gap (CondAMP-H mapped stepping stones to gap); other families add
  none.
* Reward: no product. One extra reward component ``amp_style`` = ``style_weight * r_style * dt``,
  added to the scalar reward and learned by a 24th critic value head. The 23 AME-2 components,
  the env, its observations and terminations are untouched.
* Random draws use the module's own generator, so the global RNG stream (env resets, PPO) is the
  same as without AMP.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, subtract_frame_transforms

# ------------------------------------------------------------------ groups (CondAMP-H rules)
COMMAND_GROUPS = ('standing', 'sideways', 'backward', 'slow_forward', 'walk', 'jog', 'arc')
TERRAIN_GROUPS = ('stairs_up', 'stairs_down', 'gap')
GROUPS = COMMAND_GROUPS+TERRAIN_GROUPS
NUM_GROUPS = len(GROUPS)
GROUP_INDEX = {g: i for i, g in enumerate(GROUPS)}
FAMILY_TERRAIN_GROUP = {'stair_up': 'stairs_up', 'stair_down': 'stairs_down', 'stones': 'gap', 'gap': 'gap'}
"""AME-2 board family -> terrain group; other families add none."""

_INF = math.inf
_REGIONS = {
    'standing': [(-0.1, 0.1, -0.1, 0.1, -_INF, _INF)],
    'sideways': [(-0.15, 0.15, 0.15, _INF, -_INF, _INF), (-0.15, 0.15, -_INF, -0.15, -_INF, _INF)],
    'backward': [(-_INF, -0.1, -_INF, _INF, -_INF, _INF)],
    'slow_forward': [(0.1, 0.5, -_INF, _INF, -0.3, 0.3)],
    'walk': [(0.5, 0.9, -_INF, _INF, -0.3, 0.3)],
    'jog': [(0.9, _INF, -_INF, _INF, -0.3, 0.3)],
    'arc': [(0.1, _INF, -_INF, _INF, 0.3, _INF), (0.1, _INF, -_INF, _INF, -_INF, -0.3)],
}


def _nearest(vx, vy, wz):
    p = torch.stack([vx, vy, wz], dim=-1)
    dists = []
    for g in COMMAND_GROUPS:
        best = None
        for box in _REGIONS[g]:
            lo = torch.tensor(box[0::2], dtype=p.dtype, device=p.device)
            hi = torch.tensor(box[1::2], dtype=p.dtype, device=p.device)
            d = (torch.clamp(lo-p, min=0)+torch.clamp(p-hi, min=0)).norm(dim=-1)
            best = d if best is None else torch.minimum(best, d)
        dists.append(best)
    return torch.stack(dists, dim=-1).argmin(dim=-1)


def command_group(vx, vy, wz):
    """CondAMP-H's hard thresholds: ``[B]`` heading-frame velocities -> (group index, used_nearest)."""
    ax, ay, aw = vx.abs(), vy.abs(), wz.abs()
    idx = torch.full(vx.shape, -1, dtype=torch.long, device=vx.device)

    def assign(mask, name):
        idx[(idx < 0) & mask] = GROUP_INDEX[name]
    assign((ax < 0.1) & (ay < 0.1), 'standing')
    assign((ax < 0.15) & (ay >= 0.15), 'sideways')
    assign(vx <= -0.1, 'backward')
    fwd = vx > 0.1
    assign(fwd & (aw >= 0.3), 'arc')
    assign(fwd & (vx < 0.5), 'slow_forward')
    assign(fwd & (vx >= 0.5) & (vx < 0.9), 'walk')
    assign(fwd & (vx >= 0.9), 'jog')
    left = idx < 0
    if left.any():
        idx[left] = _nearest(vx[left], vy[left], wz[left])
    return idx, left


# ------------------------------------------------------------------ observation / measurement
AMP_BODY_NAMES = ('pelvis', 'left_hip_roll_link', 'left_knee_link', 'left_ankle_roll_link',
                  'right_hip_roll_link', 'right_knee_link', 'right_ankle_roll_link',
                  'left_shoulder_roll_link', 'left_elbow_link', 'left_wrist_yaw_link',
                  'right_shoulder_roll_link', 'right_elbow_link', 'right_wrist_yaw_link')
AMP_ANCHOR_NAME = 'torso_link'
ROOT_BODY_NAME = 'pelvis'


def amp_observation(body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w, anchor_pos_w, anchor_quat_w):
    """``[N, K, 3|4]`` body states and ``[N, 3|4]`` anchor -> ``[N, 15 K]``
    (pos, first two rotation-matrix columns relative to the anchor; body-frame lin / ang velocity)."""
    n, k = body_pos_w.shape[:2]
    pos_b, quat_b = subtract_frame_transforms(anchor_pos_w[:, None].expand(n, k, 3),
                                              anchor_quat_w[:, None].expand(n, k, 4), body_pos_w, body_quat_w)
    ori_b = matrix_from_quat(quat_b)[..., :2].reshape(n, -1)
    lin_b = quat_apply_inverse(body_quat_w.reshape(-1, 4), body_lin_vel_w.reshape(-1, 3))
    ang_b = quat_apply_inverse(body_quat_w.reshape(-1, 4), body_ang_vel_w.reshape(-1, 3))
    return torch.cat([pos_b.reshape(n, -1), ori_b, lin_b.reshape(n, -1), ang_b.reshape(n, -1)], dim=-1)


def heading_velocity(quat_w, lin_vel_w, ang_vel_w):
    """``[B, 3]``: (vx, vy) in the heading (yaw-only) frame and the world yaw rate."""
    w, x, y, z = quat_w.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    c, s = torch.cos(yaw), torch.sin(yaw)
    vx = c*lin_vel_w[..., 0]+s*lin_vel_w[..., 1]
    vy = -s*lin_vel_w[..., 0]+c*lin_vel_w[..., 1]
    return torch.stack([vx, vy, ang_vel_w[..., 2]], dim=-1)


class VelocityAverage:
    """Per-env mean of the last ``window`` samples since the env's last reset."""

    def __init__(self, num_envs, window, device):
        self.window = int(window)
        self.ring = torch.zeros(self.window, num_envs, 3, device=device)
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ptr = 0

    def push(self, v):
        self.ring[self.ptr] = v
        self.ptr = (self.ptr+1) % self.window
        self.count = (self.count+1).clamp(max=self.window)
        return self.ring.sum(dim=0)/self.count[:, None]

    def reset(self, done):
        self.ring[:, done] = 0.0
        self.count[done] = 0


def trailing_mean(v, window):
    """``[T, 3]`` -> mean of samples ``t - window + 1 .. t`` (fewer at the start), as VelocityAverage."""
    c = torch.cat([torch.zeros(1, v.shape[1], dtype=v.dtype), torch.cumsum(v, dim=0)])
    t = torch.arange(1, len(v)+1)
    lo = (t-window).clamp(min=0)
    return (c[t]-c[lo])/(t-lo)[:, None]


# ------------------------------------------------------------------ data
class GroupedMotionData:
    """All clips as one ``[N, D]`` AMP-frame tensor; per group, the indices of frames that start a
    window of that group (next frame = index + 1, same clip). Motion windows are relabelled with the
    trailing-mean velocity and CondAMP-H's thresholds; windows stored with a terrain group keep it."""

    def __init__(self, data_dir, all_body_names, window=25, device='cpu', generator=None):
        data_dir = Path(data_dir)
        index = json.loads((data_dir/'index.json').read_text())
        dropped_file = data_dir/'user_dropped.json'
        dropped = set(json.loads(dropped_file.read_text())) if dropped_file.exists() else set()
        names = list(all_body_names)
        body_ids = [names.index(n) for n in AMP_BODY_NAMES]
        anchor, root = names.index(AMP_ANCHOR_NAME), names.index(ROOT_BODY_NAME)
        frames, starts = [], [[] for _ in GROUPS]
        self.clips, off = [], 0
        for r in index:
            if r['clip'].removesuffix('_M') in dropped:
                continue
            d = np.load(data_dir/r['file'])
            if int(d['fps'][0]) != 50:
                raise ValueError(f"{r['clip']}: fps {d['fps']} != 50")
            if [str(g) for g in d['group_names']] != list(GROUPS):
                raise ValueError(f"{r['clip']}: group names {list(d['group_names'])} != {list(GROUPS)}")
            pos, quat, lin, ang = (torch.tensor(d[k], dtype=torch.float32)
                                   for k in ('body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w'))
            if pos.shape[1] != len(names):
                raise ValueError(f"{r['clip']}: {pos.shape[1]} bodies, robot has {len(names)}")
            obs = amp_observation(pos[:, body_ids], quat[:, body_ids], lin[:, body_ids], ang[:, body_ids],
                                  pos[:, anchor], quat[:, anchor])
            labels = self.clip_labels(d, root, window)
            if len(labels) != len(obs)-1:
                raise ValueError(f"{r['clip']}: {len(labels)} labels for {len(obs)} frames")
            for g in range(NUM_GROUPS):
                starts[g].append(np.nonzero(labels == g)[0]+off)
            frames.append(obs)
            self.clips.append(r['clip'])
            off += len(obs)
        self.frames = torch.cat(frames).to(device)
        self.group_starts = [torch.tensor(np.concatenate(s), dtype=torch.long, device=device) for s in starts]
        self.group_counts = torch.tensor([len(s) for s in self.group_starts], device=device)
        self.group_offsets = torch.cumsum(self.group_counts, 0)-self.group_counts
        self.all_starts = torch.cat(self.group_starts)
        self.available = self.group_counts > 0
        self.dim = self.frames.shape[1]
        self.device = device
        self.generator = generator

    @staticmethod
    def clip_labels(d, root, window):
        v = heading_velocity(*(torch.tensor(d[k][:, root], dtype=torch.float64)
                               for k in ('body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w')))
        mean = trailing_mean(v, window)[:-1]   # the window ending at a transition's first frame, as at act()
        labels = command_group(*mean.T)[0].numpy().astype(np.int64)
        old = d['labels'].astype(np.int64)
        for g in TERRAIN_GROUPS:
            labels[old == GROUP_INDEX[g]] = GROUP_INDEX[g]
        return labels

    def minutes(self):
        return {g: round(float(self.group_counts[i])/50.0/60.0, 3) for i, g in enumerate(GROUPS)}

    def sample(self, masks):
        """``masks [B, G]`` -> expert ``(s, s', group [B])``: a group of the mask uniformly, then a window."""
        group = torch.multinomial(masks.float(), 1, generator=self.generator).squeeze(-1)
        n = self.group_counts[group]
        if bool((n == 0).any()):
            raise RuntimeError('a mask selects a group without expert windows')
        u = (torch.rand(group.shape, device=self.device, generator=self.generator)*n).long().clamp(max=n-1)
        idx = self.all_starts[self.group_offsets[group]+u]
        return self.frames[idx], self.frames[idx+1], group


# ------------------------------------------------------------------ modules
class Discriminator(nn.Module):
    def __init__(self, input_dim, hidden_dims=(1024, 512, 256)):
        super().__init__()
        layers, d = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.amp_linear = nn.Linear(d, 1)

    def forward(self, x):
        return self.amp_linear(self.trunk(x))


class AmpNormalizer(nn.Module):
    """Running mean / var (float64), count init 1e-4; (x - mean) / sqrt(var + 1e-4) clipped to +-10."""

    def __init__(self, dim, epsilon=1e-4, clip=10.0):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim, dtype=torch.float64))
        self.register_buffer('var', torch.ones(dim, dtype=torch.float64))
        self.register_buffer('count', torch.tensor(1e-4, dtype=torch.float64))
        self.epsilon, self.clip = epsilon, clip

    @torch.no_grad()
    def update(self, x):
        x = x.detach().double()
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = bm-self.mean
        tot = self.count+bc
        m2 = self.var*self.count+bv*bc+delta.square()*self.count*bc/tot
        self.mean.add_(delta*bc/tot)
        self.var.copy_(m2/tot)
        self.count.fill_(tot.item())

    def normalize(self, x):
        std = torch.sqrt(self.var+self.epsilon).float()
        return torch.clamp((x-self.mean.float())/std, -self.clip, self.clip)


class MaskedReplayBuffer:
    def __init__(self, dim, size, device, generator=None):
        self.states = torch.zeros(size, dim, device=device)
        self.next_states = torch.zeros(size, dim, device=device)
        self.masks = torch.zeros(size, NUM_GROUPS, device=device)
        self.size, self.step, self.num_samples = size, 0, 0
        self.generator = generator

    def insert(self, s, s_next, masks):
        n = s.shape[0]
        idx = (self.step+torch.arange(n, device=s.device)) % self.size
        self.states[idx] = s
        self.next_states[idx] = s_next
        self.masks[idx] = masks.to(self.masks.dtype)
        self.num_samples = min(self.size, self.num_samples+n)
        self.step = (self.step+n) % self.size

    def sample(self, n):
        idx = torch.randint(0, self.num_samples, (n,), device=self.states.device, generator=self.generator)
        return self.states[idx], self.next_states[idx], self.masks[idx]


STANDING_GOAL_RADIUS = 0.5
"""Policy samples get the standing group only within this goal distance (m, xy): AME-2's stand-at-goal
radius. Farther out a would-be standing sample is routed to slow_forward, so standing still away from
the goal earns no easy standing-style reward. Expert clips keep their labels."""


def route_masks(velocity, terrain_types, column_group, available, goal_distance=None):
    """``velocity [B, 3]`` (vx, vy, wz), ``terrain_types [B]`` (board column), ``column_group [cols]``
    (group index or -1), ``available [G]``, ``goal_distance [B]`` (xy, m; None = no standing rule)
    -> (mask [B, G], motion group [B], used_nearest [B])."""
    cg, nearest = command_group(velocity[:, 0], velocity[:, 1], velocity[:, 2])
    if goal_distance is not None:
        far = (cg == GROUP_INDEX['standing']) & (goal_distance >= STANDING_GOAL_RADIUS)
        cg = torch.where(far, torch.full_like(cg, GROUP_INDEX['slow_forward']), cg)
    b = velocity.shape[0]
    mask = torch.zeros(b, NUM_GROUPS, device=velocity.device)
    rows = torch.arange(b, device=velocity.device)
    mask[rows, cg] = 1.0
    tg = column_group[terrain_types]
    has = (tg >= 0) & available[tg.clamp(min=0)]
    r = torch.nonzero(has).squeeze(-1)
    mask[r, tg[r]] = 1.0
    return mask, cg, nearest


# ------------------------------------------------------------------ algorithm
SLOW_STILL_SPEED = 0.1
AMP_DATA_DIR = '~/ref/amp_groups_kit32'
AMP_DATA_DIR_ENV = 'AME2_AMP_DATA_DIR'
STYLE_NAME = 'amp_style'


@dataclass(frozen=True)
class CondAmpCfg:
    style_weight: float = 20.6          # see docs/amp.md (style/task ratio matched to CondAMP-H)
    data_dir: str = AMP_DATA_DIR
    vel_window_s: float = 0.5
    disc_hidden_dims: tuple = (1024, 512, 256)
    disc_learning_rate: float = 1e-3
    disc_num_learning_epochs: int = 5
    disc_num_mini_batches: int = 4
    replay_buffer_size: int = 100_000
    grad_pen_lambda: float = 10.0
    trunk_weight_decay: float = 1e-3
    head_weight_decay: float = 1e-1
    seed: int = 42

    def to_dict(self):
        return asdict(self)


def resolve_data_dir(d):
    return Path(os.path.expanduser(os.environ.get(AMP_DATA_DIR_ENV, d)))


class CondAmp:
    """Rollout hooks (``pre_step`` before acting, ``post_step`` after ``env.step``), the discriminator
    update and its logs. Holds no reference to PPO; the runner adds :meth:`component` to the rewards."""

    def __init__(self, env, cfg: CondAmpCfg, num_steps_per_env, device):
        raw = getattr(env, 'unwrapped', env)
        self.env, self.cfg, self.device = raw, cfg, device
        self.dt = float(raw.step_dt)
        if abs(self.dt-0.02) > 1e-9:
            raise ValueError('the 50 fps expert windows need a 0.02 s env step')
        robot = raw.scene['robot']
        names = list(robot.body_names)
        self._robot = robot
        self._body_ids = torch.tensor([names.index(n) for n in AMP_BODY_NAMES], device=device)
        self._anchor_id = names.index(AMP_ANCHOR_NAME)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(cfg.seed)
        window = round(cfg.vel_window_s/self.dt)
        self.motion = GroupedMotionData(resolve_data_dir(cfg.data_dir), names, window, device, self.generator)
        missing = [g for g in COMMAND_GROUPS if not bool(self.motion.available[GROUP_INDEX[g]])]
        if missing:
            raise ValueError(f'motion groups without expert windows: {missing}')
        terrain = raw.scene.terrain
        self.column_group = torch.tensor([GROUP_INDEX[FAMILY_TERRAIN_GROUP[f]] if f in FAMILY_TERRAIN_GROUP else -1
                                          for f in terrain.column_names], dtype=torch.long, device=device)
        dim = 15*len(AMP_BODY_NAMES)
        if self.motion.dim != dim:
            raise ValueError(f'AMP dim {self.motion.dim} != {dim}')
        # The discriminator / normaliser are built under a forked RNG: the global stream stays the baseline's.
        with torch.random.fork_rng(devices=[] if str(device) == 'cpu' else [torch.device(device)]):
            torch.manual_seed(cfg.seed)
            self.discriminator = Discriminator(2*dim+NUM_GROUPS, cfg.disc_hidden_dims).to(device)
        self.normalizer = AmpNormalizer(dim).to(device)
        self.optimizer = torch.optim.Adam(
            [{'params': self.discriminator.trunk.parameters(), 'weight_decay': cfg.trunk_weight_decay},
             {'params': self.discriminator.amp_linear.parameters(), 'weight_decay': cfg.head_weight_decay}],
            lr=cfg.disc_learning_rate)
        self.buffer = MaskedReplayBuffer(dim, cfg.replay_buffer_size, device, self.generator)
        self.vel_avg = VelocityAverage(raw.num_envs, window, device)
        self.num_transitions = raw.num_envs*num_steps_per_env
        self._amp_obs = self._mask = None
        self._reset_stats()

    # -- rollout -------------------------------------------------------------------------
    def robot_amp_obs(self):
        d, ids = self._robot.data, self._body_ids
        return amp_observation(d.body_link_pos_w[:, ids], d.body_link_quat_w[:, ids],
                               d.body_link_lin_vel_w[:, ids], d.body_link_ang_vel_w[:, ids],
                               d.body_link_pos_w[:, self._anchor_id], d.body_link_quat_w[:, self._anchor_id])

    @torch.no_grad()
    def pre_step(self):
        d = self._robot.data
        self._amp_obs = self.robot_amp_obs()
        v = heading_velocity(d.root_link_quat_w, d.root_link_lin_vel_w, d.root_link_ang_vel_w)
        tt = self.env.scene.terrain.terrain_types.to(self.device)
        goal_d = self.env.command_manager.get_command('base_pose')[:, :2].norm(dim=1).to(self.device)
        mean_v = self.vel_avg.push(v)
        self._mask, cg, nearest = route_masks(mean_v, tt, self.column_group, self.motion.available, goal_d)
        # diagnostics only: slow_forward samples whose 0.5 s mean horizontal pelvis speed is < 0.1 m/s
        # (marching in place; these are the far-from-goal samples rerouted from standing)
        self._slow = cg == GROUP_INDEX['slow_forward']
        self._slow_still = self._slow & (mean_v[:, :2].norm(dim=1) < SLOW_STILL_SPEED)
        self._stats['nearest'] += nearest.float().sum().item()
        self._stats['envs'] += nearest.numel()

    @torch.no_grad()
    def style_reward(self, s, s_next, mask):
        n = self.normalizer
        d = self.discriminator(torch.cat([n.normalize(s), n.normalize(s_next), mask], dim=-1)).squeeze(-1)
        return torch.clamp(1.0-0.25*(d-1.0).square(), min=0.0), d

    @torch.no_grad()
    def post_step(self, dones):
        """-> r_style [B] in [0, 1] of the transition just taken."""
        if self._amp_obs is None or self._mask is None:
            raise RuntimeError('pre_step() must run before post_step()')
        done = dones.to(self.device).bool()
        nxt = torch.where(done[:, None], self._amp_obs, self.robot_amp_obs())
        style, d = self.style_reward(self._amp_obs, nxt, self._mask)
        self.buffer.insert(self._amp_obs, nxt, self._mask)
        self.vel_avg.reset(done)
        st, m = self._stats, self._mask.double()
        st['style'] += style.mean().item(); st['d_policy_rollout'] += d.mean().item(); st['n'] += 1
        st['g_style'] += (m*style.double()[:, None]).sum(0).cpu()
        st['g_n'] += m.sum(0).cpu()
        sl, ss = self._slow.double(), self._slow_still.double()
        st['slow_n'] += sl.sum().item(); st['slow_style'] += (sl*style.double()).sum().item()
        st['still_n'] += ss.sum().item(); st['still_style'] += (ss*style.double()).sum().item()
        self._amp_obs = self._mask = None
        return style

    def component(self, style):
        """The ``amp_style`` reward component of one step (same dt scaling as the 23 AME-2 terms)."""
        return self.cfg.style_weight*style*self.dt

    # -- update --------------------------------------------------------------------------
    def _reset_stats(self):
        z = lambda: torch.zeros(NUM_GROUPS, dtype=torch.float64)  # noqa: E731
        self._stats = dict(style=0.0, d_policy_rollout=0.0, n=0, nearest=0.0, envs=0, g_style=z(), g_n=z(),
                           slow_n=0.0, slow_style=0.0, still_n=0.0, still_style=0.0)

    def update(self):
        cfg = self.cfg
        steps = cfg.disc_num_learning_epochs*cfg.disc_num_mini_batches
        mbs = self.num_transitions//cfg.disc_num_mini_batches
        acc = dict(loss=0.0, grad_pen=0.0, d_policy=0.0, d_expert=0.0)
        z = lambda: torch.zeros(NUM_GROUPS, dtype=torch.float64)  # noqa: E731
        de_sum, de_n, dp_sum, dp_n = z(), z(), z(), z()
        n = self.normalizer
        for _ in range(steps):
            ps, pns, pm = self.buffer.sample(mbs)
            es, ens, eg = self.motion.sample(pm)
            with torch.no_grad():
                ps_n, pns_n, es_n, ens_n = (n.normalize(x) for x in (ps, pns, es, ens))
            d_p = self.discriminator(torch.cat([ps_n, pns_n, pm], dim=-1))
            d_e = self.discriminator(torch.cat([es_n, ens_n, pm], dim=-1))
            loss = 0.5*(nn.functional.mse_loss(d_e, torch.ones_like(d_e))
                        + nn.functional.mse_loss(d_p, -torch.ones_like(d_p)))
            x = torch.cat([es, ens], dim=-1).detach().requires_grad_(True)
            dx = self.discriminator(torch.cat([x, pm], dim=-1))
            (gr,) = torch.autograd.grad(dx, x, torch.ones_like(dx), create_graph=True, retain_graph=True)
            gp = cfg.grad_pen_lambda*gr.norm(2, dim=1).pow(2).mean()
            self.optimizer.zero_grad()
            (loss+gp).backward()
            self.optimizer.step()
            n.update(ps)
            n.update(es)
            acc['loss'] += loss.item(); acc['grad_pen'] += gp.item()
            acc['d_policy'] += d_p.mean().item(); acc['d_expert'] += d_e.mean().item()
            with torch.no_grad():
                oh = nn.functional.one_hot(eg, NUM_GROUPS).double()
                de_sum += (oh*d_e.double()).sum(0).cpu(); de_n += oh.sum(0).cpu()
                pmd = pm.double()
                dp_sum += (pmd*d_p.double()).sum(0).cpu(); dp_n += pmd.sum(0).cpu()
        out = {f'AMP/disc_{k}': v/steps for k, v in acc.items()}
        st = self._stats
        if st['n']:
            out['AMP/style_reward'] = st['style']/st['n']            # mean r_style per step, in [0, 1]
            out['AMP/style_component'] = self.cfg.style_weight*out['AMP/style_reward']   # per second
            out['AMP/d_policy_rollout'] = st['d_policy_rollout']/st['n']
        out['AMP/nearest_rule_share'] = st['nearest']/max(st['envs'], 1)
        out['AMP/slow_forward_still_share'] = st['still_n']/max(st['slow_n'], 1)
        out['AMP/slow_forward_still_style'] = st['still_style']/st['still_n'] if st['still_n'] else float('nan')
        out['AMP/slow_forward_style'] = st['slow_style']/st['slow_n'] if st['slow_n'] else float('nan')
        for i, g in enumerate(GROUPS):
            if de_n[i] > 0:
                out[f'AMP_group/d_expert/{g}'] = float(de_sum[i]/de_n[i])
            if dp_n[i] > 0:
                out[f'AMP_group/d_policy/{g}'] = float(dp_sum[i]/dp_n[i])
            if st['g_n'][i] > 0:
                out[f'AMP_group/style/{g}'] = float(st['g_style'][i]/st['g_n'][i])
            out[f'AMP_group/env_share/{g}'] = float(st['g_n'][i])/max(st['envs'], 1)
        self._reset_stats()
        return out

    # -- checkpoint ----------------------------------------------------------------------
    def state_dict(self):
        b = self.buffer
        return dict(discriminator=self.discriminator.state_dict(), normalizer=self.normalizer.state_dict(),
                    optimizer=self.optimizer.state_dict(), cfg=self.cfg.to_dict(),
                    generator=self.generator.get_state(),
                    replay_buffer=dict(states=b.states, next_states=b.next_states, masks=b.masks,
                                       step=b.step, num_samples=b.num_samples))

    def load_state_dict(self, state):
        """Older checkpoints have no generator / replay buffer: those start fresh (the buffer refills in
        about 4 iterations)."""
        self.discriminator.load_state_dict(state['discriminator'])
        self.normalizer.load_state_dict(state['normalizer'])
        self.optimizer.load_state_dict(state['optimizer'])
        if 'generator' in state:
            self.generator.set_state(state['generator'].cpu())
        if 'replay_buffer' in state:
            r, b = state['replay_buffer'], self.buffer
            if r['states'].shape != b.states.shape:
                raise ValueError('AMP replay buffer shape mismatch')
            b.states.copy_(r['states']); b.next_states.copy_(r['next_states']); b.masks.copy_(r['masks'])
            b.step, b.num_samples = int(r['step']), int(r['num_samples'])
