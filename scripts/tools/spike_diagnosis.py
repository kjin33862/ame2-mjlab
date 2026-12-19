"""Attribute reward-spike episodes by terrain family and classify them (CPU, diagnostics only).

The stopped lab run logged only board-wide means, so its spikes cannot be traced back to
envs. This reproduces its early conditions: the same task, terrain code and backend
settings, the initial (untrained, std 1) policy, stochastic actions, on a reduced board of
--rows x --cols tiles (the source family mix over fewer columns), on the CPU device.

Every completed episode is recorded with its family, terrain level, return, its worst spike
step (reward excluding the early-termination penalty, and the joint_pos_limits part), and
whether any robot body tunnelled (ame2_mjlab.diagnostics: a link origin > 5 cm below the
lowest native surface within +-7.5 cm). Spike episodes are classified:

  tunnelling  any body tunnelled during the episode
  wedging     no tunnelling, joint_pos_limits dominates the spike step (joints forced past limits)
  other       neither

  nice -n 10 .venv/bin/python scripts/tools/spike_diagnosis.py --envs 64 --steps 1500 --out OUT.json
"""
import argparse
import json
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envs', type=int, default=64)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--rows', type=int, default=6)
    ap.add_argument('--cols', type=int, default=20)
    ap.add_argument('--stones-base', type=float, default=None, help='override native.STONES_BASE')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--terrain-profile', default='exact', choices=('exact', 'lite'))
    ap.add_argument('--stones', default=None, choices=('hfield', 'box', 'mesh'),
                    help='default hfield (the env default) with --terrain-profile exact')
    ap.add_argument('--out', required=True)
    ap.add_argument('--record', default=None, help='dir: save qpos and entry info of tunnelled and some normal-fall episodes')
    ap.add_argument('--history', type=int, default=600, help='steps of qpos / body history kept per env')
    args = ap.parse_args()
    import os
    os.environ['AME2_COUNT_OVERFLOW'] = '1'
    import torch
    torch.set_num_threads(4)
    from ame2_mjlab.cli import configure_cache
    configure_cache()
    from ame2_mjlab.terrains import native
    if args.stones_base is not None:
        native.STONES_BASE = args.stones_base
    from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
    from ame2_mjlab.tasks.g1.environment import Ame2Env
    from ame2_mjlab.learning.models import build_models
    from ame2_mjlab.diagnostics import EnvProbe, TrainingDiagnostics, SPIKE_STEP_REWARD
    from ame2_mjlab.hfield_contacts import current_hfield_contact_cap
    from ame2_mjlab.mdp.rewards import REWARD_NAMES
    from tensordict import TensorDict
    cfg = make_env_cfg('lab')
    cfg.scene.num_envs = args.envs
    cfg.seed = args.seed
    cfg.scene.terrain.source_cfg.num_rows = args.rows
    cfg.scene.terrain.source_cfg.num_cols = args.cols
    from ame2_mjlab.cli import resolve_stones, set_terrain
    set_terrain(cfg, args.terrain_profile, resolve_stones(args.terrain_profile, args.stones, 'hfield'))
    t0 = time.time()
    env = Ame2Env(cfg, device='cpu')
    build_s = time.time()-t0
    env.ame2_probe = EnvProbe(env)
    diag = TrainingDiagnostics(env, current_hfield_contact_cap(), list(REWARD_NAMES))
    terrain = env.scene.terrain
    family = [terrain.column_names[c] for c in terrain.terrain_types.tolist()]
    term_i, jpl_i = REWARD_NAMES.index('early_termination_penalty'), REWARD_NAMES.index('joint_pos_limits')
    actor, _ = build_models(env.ame2_layout.critic_dim, 'cpu')
    obs, _ = env.reset()
    n = args.envs
    ep_ret = torch.zeros(n); ep_len = torch.zeros(n, dtype=torch.long)
    worst = torch.zeros(n); worst_jpl = torch.zeros(n); worst_term = [''] * n
    tunnel = torch.zeros(n, dtype=torch.bool); depth = torch.full((n,), -np.inf)
    level = terrain.terrain_levels.clone()
    episodes = []
    t1 = time.time()
    overflow = 0
    rec = Recorder(env, args.record, args.history) if args.record else None

    def write(steps_done):
        if rec:
            rec.flush()
        out = dict(envs=n, steps=steps_done, rows=args.rows, cols=args.cols, stones_base=native.STONES_BASE,
                   terrain_profile=args.terrain_profile, stones=cfg.scene.terrain.stones,
                   build_s=build_s, run_s=time.time()-t1, overflow_lines=overflow,
                   by_family=summarise(episodes), spike_episodes=[x for x in episodes if x['spike']],
                   tunnelled_episodes=[x for x in episodes if x['tunnelled']], n_episodes=len(episodes))
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=1)
        return out

    with torch.inference_mode():
        for step in range(args.steps):
            action = actor(TensorDict(obs, batch_size=[n]), stochastic_output=True)
            obs, reward, terminated, truncated, extras = env.step(action)
            diag.step(extras, terminated | truncated)
            comp = extras['reward_components']
            penalty = comp.sum(-1)-comp[:, term_i]
            better = penalty < worst
            worst = torch.where(better, penalty, worst)
            worst_jpl = torch.where(better, comp[:, jpl_i], worst_jpl)
            for e in better.nonzero().flatten().tolist():
                worst_term[e] = REWARD_NAMES[int(torch.cat([comp[e, :term_i], comp[e, term_i+1:]]).argmin())+(int(torch.cat([comp[e, :term_i], comp[e, term_i+1:]]).argmin()) >= term_i)]
            probe = extras['ame2_probe']
            tunnel |= probe['tunnel']; depth = torch.maximum(depth, probe['tunnel_depth'])
            ep_ret += reward; ep_len += 1
            done = (terminated | truncated)
            if rec:
                rec.push(probe)
            for e in done.nonzero().flatten().tolist():
                spike = bool(worst[e] < SPIKE_STEP_REWARD)
                kind = ('tunnelling' if tunnel[e] else 'wedging' if spike and worst_jpl[e] <= .5*worst[e] else 'other') if spike else None
                episodes.append(dict(env=e, family=family[e], level=int(level[e]), length=int(ep_len[e]),
                                     ret=float(ep_ret[e]), spike=spike, kind=kind, worst_step_penalty=float(worst[e]),
                                     worst_step_jpl=float(worst_jpl[e]), worst_term=worst_term[e],
                                     tunnelled=bool(tunnel[e]), max_body_below_surface_m=float(depth[e]),
                                     terminated=bool(terminated[e])))
                if rec:
                    rec.episode_end(e, episodes[-1], int(ep_len[e]), len(episodes)-1)
                ep_ret[e] = 0; ep_len[e] = 0; worst[e] = 0; worst_jpl[e] = 0; worst_term[e] = ''
                tunnel[e] = False; depth[e] = -np.inf
            level = terrain.terrain_levels.clone()
            if step % 100 == 99:
                s = [x for x in episodes if x['spike']]
                print(f'step {step+1} {time.time()-t1:.0f}s episodes {len(episodes)} spikes {len(s)} '
                      f'tunnelling {sum(x["tunnelled"] for x in episodes)}', flush=True)
                overflow += diag.finish_iteration()['Diag/all/overflow_lines']
                write(step+1)
    overflow += diag.finish_iteration()['Diag/all/overflow_lines']
    out = write(args.steps)
    print('RESULT', json.dumps(dict(by_family=out['by_family'], overflow=overflow, episodes=len(episodes))), flush=True)
    env.close()


class Recorder:
    """Ring buffers of qpos and robot body positions; on a tunnelled episode end, finds where
    the first tunnelled body entered the solid and saves the episode for rendering.

    Entry: the first step at which any body is flagged (pooled depth > TUNNEL_TOL); that
    body is followed back to the last step it was outside the solid on the raw (unpooled)
    surface; the step after is the entry step. With S the raw top at the entry xy and L the
    lowest raw top of the tile (the pit bottom on floor-less stones tiles):
      pit_bottom  S <= L + 2 cm (the body went down through the pit floor)
      stone_top   the body was at or above S before entering (came down through the top)
      side_wall   it was below S beside the stone and entered sideways
    """

    def __init__(self, env, out_dir, history):
        import pathlib, mujoco
        from ame2_mjlab.diagnostics import TUNNEL_TOL
        self.dir = pathlib.Path(out_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.env, self.H, self.tol = env, history, TUNNEL_TOL
        self.robot = env.scene['robot']
        self.map = env.ame2_probe.map
        env.ame2_probe.keep_state = True
        self.body_names = list(self.robot.body_names)
        self.qpos = torch.zeros(history, env.num_envs, env.sim.data.qpos.shape[-1])
        self.pos = torch.zeros(history, env.num_envs, len(self.body_names), 3)
        self.t = 0
        self.saved, self.normal = [], 0
        mujoco.mj_saveModel(env.sim.mj_model, str(self.dir/'model.mjb'), None)
        terrain = env.scene.terrain
        self.tile = 12.
        self.rows, self.cols = terrain.cfg.source_cfg.num_rows, terrain.cfg.source_cfg.num_cols

    def push(self, probe):
        k = self.t % self.H
        self.qpos[k] = probe['qpos'].float().cpu()          # pre-reset state of this step
        self.pos[k] = probe['body_pos'].float().cpu()
        self.t += 1

    def _raw(self, xy):
        i, j, inside = self.map.index(xy)
        return torch.where(inside, self.map.raw[i, j].float(), torch.full_like(xy[..., 0], -float('inf')))

    def _tile_min(self, xy):
        r = int((xy[0]-self.map.x0)//self.tile); c = int((xy[1]-self.map.y0)//self.tile)
        n = int(round(self.tile/self.map.pitch))
        block = self.map.raw[r*n:(r+1)*n, c*n:(c+1)*n].float()
        return float(block[torch.isfinite(block)].min()), r, c

    def episode_end(self, e, info, length, index):
        L = min(length, self.H, self.t)
        idx = [(self.t-L+s) % self.H for s in range(L)]
        q, p = self.qpos[idx, e], self.pos[idx, e]                        # (L, nq), (L, B, 3)
        normal = (not info['tunnelled'] and not info['spike'] and info['terminated'] and info['family'] == 'stones'
                  and length > 50 and self.normal < 5)
        if not info['tunnelled'] and not normal:
            return
        entry = None
        if info['tunnelled']:
            pooled = self.map.depth_in_solid(p.to(self.map.raw.device)).cpu()        # (L, B)
            flagged = (pooled > self.tol).any(-1).nonzero().flatten()
            if len(flagged):
                t = int(flagged[0]); b = int(pooled[t].argmax())
                raw = (self._raw(p[:, b, :2].to(self.map.raw.device)).cpu()-p[:, b, 2])   # >0: below raw top
                s = t
                while s > 0 and raw[s] > 0:
                    s -= 1
                en = min(s+1, t)
                S = float(self._raw(p[en, b, :2].to(self.map.raw.device)))
                Lmin, r, c = self._tile_min(p[en, b, :2].tolist())
                zprev = float(p[s, b, 2])
                kind = 'pit_bottom' if S <= Lmin+.02 else 'stone_top' if zprev >= S-.01 else 'side_wall'
                vel = (p[en, b]-p[s, b])/.02 if en > s else torch.zeros(3)
                entry = dict(kind=kind, body=self.body_names[b], flag_step=t, entry_step=en, before_step=s,
                             pos_before=p[s, b].tolist(), pos_entry=p[en, b].tolist(), surface_at_entry=S,
                             tile_lowest=Lmin, tile_row=r, tile_col=c, raw_depth_at_entry=float(raw[en]),
                             speed_into=vel.tolist(), max_pooled_depth=float(pooled.max()),
                             history_truncated=length > L)
                info['entry'] = entry
        name = f'ep{index:05d}_{"tunnel" if info["tunnelled"] else "normal"}'
        np.savez_compressed(self.dir/f'{name}.npz', qpos=q.numpy(), body_pos=p.numpy(), env=e)
        self.saved.append(dict(file=f'{name}.npz', episode=index, **{k: v for k, v in info.items()}))
        self.normal += normal

    def flush(self):
        with open(self.dir/'index.json', 'w') as f:
            json.dump(dict(body_names=self.body_names, episodes=self.saved), f, indent=1)


def summarise(episodes):
    by_family = {}
    for x in episodes:
        f = by_family.setdefault(x['family'], dict(episodes=0, spikes=0, tunnelling=0, wedging=0, other=0,
                                                   tunnelled_any=0, worst_return=0.))
        f['episodes'] += 1
        f['tunnelled_any'] += x['tunnelled']
        if x.get('entry'):
            k = 'entry_'+x['entry']['kind']; f[k] = f.get(k, 0)+1
        f['worst_return'] = min(f['worst_return'], x['ret'])
        if x['spike']:
            f['spikes'] += 1; f[x['kind']] += 1
    return by_family


if __name__ == '__main__':
    main()
