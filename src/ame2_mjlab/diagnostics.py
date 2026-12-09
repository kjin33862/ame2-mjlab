"""Training diagnostics (logging only; nothing here changes observations, rewards or learning).

Per iteration, by terrain family (the env's board column family):

- episodes        completed episodes
- spike_episodes  episodes with a spike step: the step's reward excluding the early-termination
                  penalty is below SPIKE_STEP_REWARD (-10, i.e. worse than a whole termination
                  penalty in one step; a typical episode totals about -1)
- tunnel_episodes episodes in which any robot body was tunnelling at any step
- tunnel_steps    env steps with a tunnelling body
- spike_tunnel    spike episodes that also tunnelled; spike_episodes - spike_tunnel are
                  spikes without tunnelling (wedging or other)
- cap_risk_steps  env steps whose contact-cap load estimate reaches the cap (see below)

Tunnelling: a robot body's link origin lies inside solid terrain, more than TUNNEL_TOL below the
lowest native surface within +-1 cell (0.05 m cells, so +-0.075 m) of its xy and above the
underside of the top solid there. Under an hfield everything counts (nothing may lie beneath
one); under a box only the box itself (pallet slats and other floating boxes have open space
below). Cells without terrain (source voids, off the board) never count, nor does anything next
to them. The maps are ray-cast from the native board once at build time
(terrains/native.surface_grid). It is checked on the state before resets, so terminal steps
are included.

Tunnelling events: an event starts at the first tunnelling step of an env and lasts while the env keeps
tunnelling (it ends when the env stops tunnelling or its episode ends). Each event is recorded with
its env, family, column, tile level, the deepest body, its depth, the body's speed at that step
(impact speed and vertical velocity) and the terrain geom above the body (the geom it entered:
first terrain hit of a ray cast up from the body, on a CPU copy of the static board).
``TunnelStopRule`` turns them into the run's stop rule (one event deeper than 0.2 m, or more than 3
events within any 100 iterations).

Contact-cap overflows: the backend only printf's them, without ids. ``OverflowCounter`` counts
those lines exactly from this process's stdout (and drops them from the log). Per family, the
cap load estimate counts, for every robot collision geom, the surface-map cells inside its
bounding-sphere footprint that reach its lowest point, scaled to the tile hfield's prisms (two
per cell at the hfield pitch). It is an upper bound of the backend's per-pair contact count;
an exact overflow line in an iteration is attributed to the families flagged in that iteration.
"""
from __future__ import annotations

import os
import threading

import numpy as np
import torch

SPIKE_STEP_REWARD = -10.
TUNNEL_TOL = .05
OVERFLOW_TEXT = b'height field collision overflow'
OVERFLOW_CONTINUATION = b' decrease the number of hfield rows/cols'


class OverflowCounter:
    """Counts (and removes) the backend's hfield overflow lines from this process's fd 1."""

    def __init__(self):
        self.count = 0
        self._lock = threading.Lock()
        self._out = os.dup(1)
        r, w = os.pipe()
        os.dup2(w, 1)
        os.close(w)
        self._r = r
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        import atexit
        atexit.register(self.close)

    def close(self):
        """Restore fd 1 (the reader drains what is left and exits)."""
        import sys
        if self._thread is None:
            return
        try:
            sys.stdout.flush()
        except Exception:
            pass
        os.dup2(self._out, 1)
        self._thread.join(timeout=5)
        self._thread = None

    def _run(self):
        buf, skip = b'', False
        while True:
            try:
                chunk = os.read(self._r, 1 << 16)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            *lines, buf = buf.split(b'\n')
            keep = []
            for line in lines:
                if OVERFLOW_TEXT in line:
                    with self._lock:
                        self.count += 1
                    skip = True
                    continue
                if skip and line.startswith(OVERFLOW_CONTINUATION):
                    skip = False
                    continue
                skip = False
                keep.append(line)
            if keep:
                os.write(self._out, b'\n'.join(keep)+b'\n')
        if buf:
            os.write(self._out, buf)

    def take(self):
        with self._lock:
            n, self.count = self.count, 0
        return n


class SurfaceMap:
    """Board surface on the device: top surface min-pooled over each cell's 3x3 neighbourhood
    (cells without terrain count as -inf, so nothing next to a void or off the board is
    flagged) and the underside of the top solid in the cell (-inf under an hfield)."""

    def __init__(self, terrain, device):
        top = torch.from_numpy(np.nan_to_num(terrain.surface_map, nan=-np.inf, posinf=np.inf, neginf=-np.inf))
        pooled = -torch.nn.functional.max_pool2d(-top[None, None], 3, 1, 1)[0, 0]
        under = torch.from_numpy(np.nan_to_num(terrain.underside_map, nan=np.inf, posinf=np.inf, neginf=-np.inf))
        self.surface = pooled.to(device=device, dtype=torch.float16)
        self.raw = top.to(device=device, dtype=torch.float16)
        self.under = under.to(device=device, dtype=torch.float16)
        self.pitch = terrain.surface_pitch
        self.x0, self.y0 = terrain.surface_origin

    def index(self, xy):
        i = ((xy[..., 0]-self.x0)/self.pitch).floor().long()
        j = ((xy[..., 1]-self.y0)/self.pitch).floor().long()
        inside = (i >= 0) & (i < self.surface.shape[0]) & (j >= 0) & (j < self.surface.shape[1])
        return i.clamp(0, self.surface.shape[0]-1), j.clamp(0, self.surface.shape[1]-1), inside

    def lowest(self, xy):
        i, j, inside = self.index(xy)
        return torch.where(inside, self.surface[i, j].float(), torch.full_like(xy[..., 0], -float('inf')))

    def underside(self, xy):
        i, j, inside = self.index(xy)
        return torch.where(inside, self.under[i, j].float(), torch.full_like(xy[..., 0], float('inf')))

    def depth_in_solid(self, pos):
        """How far each point lies below the (pooled) top surface while inside the top solid; -inf if not."""
        low, under = self.lowest(pos[..., :2]), self.underside(pos[..., :2])
        inside = torch.isfinite(low) & (pos[..., 2] > under)
        return torch.where(inside, low-pos[..., 2], torch.full_like(low, -float('inf')))


class EnvProbe:
    """Per-env tunnelling flags and contact-cap load, computed by the env before resets."""

    def __init__(self, env):
        terrain = env.scene.terrain
        # The maps and lookups live on the CPU (≈0.25 GB of VRAM otherwise); the env step
        # already synchronizes with the host every step, so only ~0.5 MB moves per step.
        self.out_device = env.device
        dev = 'cpu'
        self.map = SurfaceMap(terrain, dev)
        robot = env.scene['robot']
        m = env.sim.mj_model
        robot_geoms = [int(g) for g in torch.as_tensor(robot.indexing.geom_ids).tolist()]
        geoms = [g for g in robot_geoms if m.geom_contype[g] or m.geom_conaffinity[g]]
        if not geoms:
            raise RuntimeError('robot collision geoms not found')
        self.geom_ids = torch.tensor(geoms, device=env.device)
        self.geom_rbound = torch.tensor(m.geom_rbound[geoms], device=dev, dtype=torch.float32)
        k = int(np.ceil(m.geom_rbound[geoms].max()/self.map.pitch))
        o = torch.arange(-k, k+1, device=dev)
        self.offsets = torch.stack(torch.meshgrid(o, o, indexing='ij'), -1).reshape(-1, 2)        # (K, 2)
        cell_reach = self.offsets.float().norm(dim=-1)*self.map.pitch                             # (K,)
        self.in_footprint = cell_reach[None] <= self.geom_rbound[:, None]+self.map.pitch/2         # (G, K)
        cfg = env.cfg.scene.terrain
        # prisms per surface-map cell: two triangles per hfield cell; stones use their own pitch
        fam = terrain.column_names
        pitch = torch.tensor([(cfg.stones_pitch if cfg.stones == 'hfield' else float('inf')) if f == 'stones' else cfg.hfield_pitch
                              for f in fam], device=dev)          # exact stone geoms: no prisms
        self.prisms_per_cell = 2*(self.map.pitch/pitch)**2                                          # per column
        self.env_column = terrain.terrain_types.to(dev)
        self.data = env.sim.data
        self.robot = robot
        self.keep_state = False          # diagnosis scripts: also return pre-reset qpos and body positions
        self.body_names = list(robot.body_names)
        self.terrain = terrain
        self.mj_model = m
        self._board = None               # CPU MjData of the static board (built at the first event)

    def _board_data(self):
        """CPU MjData with the robot parked far below the board: only terrain geoms can be hit."""
        if self._board is None:
            import mujoco
            m = self.mj_model
            d = mujoco.MjData(m)
            for j in range(m.njnt):
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    d.qpos[m.jnt_qposadr[j]+2] = -1e4
            mujoco.mj_kinematics(m, d)
            self._board = d
        return self._board

    def entered_geom(self, pos):
        """Terrain geom the point is inside: the first geom hit by a ray cast up from the point
        (from inside a solid the ray exits through its top). Returns (name, distance to the hit)."""
        import mujoco
        m, d = self.mj_model, self._board_data()
        geomid = np.array([-1], np.int32)
        groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)      # terrain geoms are group 0
        dist = mujoco.mj_ray(m, d, np.asarray(pos, np.float64), np.array([0., 0., 1.]), groups, 1, -1, geomid)
        g = int(geomid[0])
        if g < 0:
            return None, None
        name = m.geom(g).name or f'geom{g}'
        return name, float(dist)

    def events(self, below, tunnel):
        """Details of each tunnelling env at this step (rare: only computed when something tunnels)."""
        ids = torch.nonzero(tunnel).flatten().tolist()
        if not ids:
            return []
        depth, body = below.max(-1)
        pos = self.robot.data.body_link_pos_w
        vel = self.robot.data.body_link_lin_vel_w
        levels = self.terrain.terrain_levels
        out = []
        for e in ids:
            b = int(body[e])
            p = pos[e, b].detach().to('cpu', torch.float64).numpy()
            v = vel[e, b].detach().to('cpu', torch.float64).numpy()
            col = int(self.env_column[e])
            geom, geom_dist = self.entered_geom(p)
            out.append(dict(env=e, family=self.terrain.column_names[col], column=col, level=int(levels[e]),
                            body=self.body_names[b], depth=float(depth[e]), pos=[round(float(x), 4) for x in p],
                            speed=float(np.linalg.norm(v)), vz=float(v[2]), geom=geom,
                            geom_top_above=geom_dist))
        return out

    @torch.no_grad()
    def __call__(self):
        pos = self.robot.data.body_link_pos_w.to('cpu', torch.float32)           # (N, B, 3) robot bodies
        below = self.map.depth_in_solid(pos)                                     # (N, B)
        tunnel = (below > TUNNEL_TOL).any(-1)
        # contact-cap load estimate per env (max over geoms)
        gpos = self.data.geom_xpos[:, self.geom_ids].to('cpu', torch.float32)    # (N, G, 3)
        i, j, inside = self.map.index(gpos[..., :2])
        ii = (i[..., None]+self.offsets[:, 0]).clamp(0, self.map.raw.shape[0]-1)
        jj = (j[..., None]+self.offsets[:, 1]).clamp(0, self.map.raw.shape[1]-1)
        h = self.map.raw[ii, jj].float()                                          # -inf: no terrain                                          # (N, G, K)
        lowest_point = (gpos[..., 2]-self.geom_rbound)[..., None]
        cells = ((h >= lowest_point) & self.in_footprint[None] & inside[..., None]).sum(-1).float()
        load = (cells*self.prisms_per_cell[self.env_column][:, None]).amax(-1)
        dev = self.out_device
        out = dict(tunnel=tunnel.to(dev), tunnel_depth=below.amax(-1).to(dev), cap_load=load.to(dev),
                   events=self.events(below, tunnel))
        if self.keep_state:
            out.update(qpos=torch.as_tensor(self.data.qpos).clone(), body_pos=pos.to(dev))
        return out


class TrainingDiagnostics:
    """Accumulates per-family episode statistics in the runner (no effect on learning)."""

    def __init__(self, env, cap, components_names):
        raw = getattr(env, 'unwrapped', env)
        terrain = raw.scene.terrain
        self.families = sorted(set(terrain.column_names))
        fam_index = {f: k for k, f in enumerate(self.families)}
        self.env_family = torch.tensor([fam_index[terrain.column_names[c]] for c in terrain.terrain_types.tolist()],
                                       device=raw.device)
        self.cap = cap
        self.term_index = components_names.index('early_termination_penalty')
        self.jpl_index = components_names.index('joint_pos_limits')
        n = raw.num_envs
        self.ep_spike = torch.zeros(n, dtype=torch.bool, device=raw.device)
        self.ep_tunnel = torch.zeros(n, dtype=torch.bool, device=raw.device)
        self.overflow = OverflowCounter() if os.environ.get('AME2_COUNT_OVERFLOW', '1') == '1' else None
        self.totals = dict(tunnel_episodes=0, tunnel_steps=0, tunnel_events=0, overflow_lines=0)
        self.open_events = {}            # env -> its current tunnelling event (dict, depth updated in place)
        self.last_events = []            # events started in the last finished iteration
        self.last_max_tunnel_depth = 0.  # deepest tunnelling step in the last finished iteration
        self.step_in_iteration = 0
        self._reset_iteration()

    def _reset_iteration(self):
        F = len(self.families)
        z = lambda: torch.zeros(F, dtype=torch.long, device=self.env_family.device)
        self.it = {k: z() for k in ('episodes', 'spike_episodes', 'tunnel_episodes', 'tunnel_steps',
                                    'spike_tunnel', 'cap_risk_steps')}
        self.max_cap_load = torch.zeros(F, device=self.env_family.device)
        self.max_tunnel_depth = torch.full((F,), -float('inf'), device=self.env_family.device)
        self.spike_jpl = []
        self.events = []
        self.max_step_depth = 0.
        self.step_in_iteration = 0

    def step(self, extras, dones):
        probe = extras.get('ame2_probe')
        comp = extras['reward_components']
        penalty = comp.sum(-1)-comp[:, self.term_index]
        spike = penalty < SPIKE_STEP_REWARD
        if spike.any():
            self.spike_jpl.append(comp[spike, self.jpl_index])
        self.ep_spike |= spike
        fam = self.env_family
        if probe is not None:
            tunnel = probe['tunnel']
            self.ep_tunnel |= tunnel
            self.it['tunnel_steps'].index_add_(0, fam, tunnel.long())
            self.it['cap_risk_steps'].index_add_(0, fam, (probe['cap_load'] >= self.cap).long())
            self.max_cap_load.scatter_reduce_(0, fam, probe['cap_load'], 'amax')
            self.max_tunnel_depth.scatter_reduce_(0, fam, probe['tunnel_depth'], 'amax')
            self._track_events(probe)
        self.step_in_iteration += 1
        done = dones.bool()
        if done.any():
            f = fam[done]
            one = torch.ones_like(f)
            self.it['episodes'].index_add_(0, f, one)
            self.it['spike_episodes'].index_add_(0, f, self.ep_spike[done].long())
            self.it['tunnel_episodes'].index_add_(0, f, self.ep_tunnel[done].long())
            self.it['spike_tunnel'].index_add_(0, f, (self.ep_spike & self.ep_tunnel)[done].long())
            self.ep_spike[done] = False
            self.ep_tunnel[done] = False
            for e in torch.nonzero(done).flatten().tolist():
                self.open_events.pop(e, None)

    def _track_events(self, probe):
        tunnel = probe['tunnel']
        details = {ev['env']: ev for ev in probe.get('events', [])}
        if tunnel.any():
            self.max_step_depth = max(self.max_step_depth, probe['tunnel_depth'][tunnel].max().item())
        for e in list(self.open_events):
            if not bool(tunnel[e]):
                del self.open_events[e]                 # stopped tunnelling: the event is over
        for e, ev in details.items():
            if e in self.open_events:
                self.open_events[e]['depth'] = max(self.open_events[e]['depth'], ev['depth'])
            else:
                ev = dict(ev, step=self.step_in_iteration)
                self.open_events[e] = ev
                self.events.append(ev)

    def finish_iteration(self):
        """Scalars for this iteration; also resets the per-iteration counters."""
        out = {}
        counts = {k: v.tolist() for k, v in self.it.items()}
        loads = self.max_cap_load.tolist(); depth = self.max_tunnel_depth.tolist()
        for k, f in enumerate(self.families):
            for key, values in counts.items():
                out[f'Diag/{f}/{key}'] = values[k]
            out[f'Diag/{f}/max_cap_load'] = loads[k]
            out[f'Diag/{f}/max_body_below_surface_m'] = depth[k] if np.isfinite(depth[k]) else 0.
        for key, values in counts.items():
            out[f'Diag/all/{key}'] = sum(values)
        overflow = self.overflow.take() if self.overflow else 0
        out['Diag/all/overflow_lines'] = overflow
        out['Diag/all/spike_step_jpl_min'] = (torch.cat(self.spike_jpl).min().item() if self.spike_jpl else 0.)
        if overflow:
            for k, f in enumerate(self.families):
                out[f'Diag/{f}/overflow_lines_attributed'] = overflow if counts['cap_risk_steps'][k] else 0
        self.totals['tunnel_episodes'] += sum(counts['tunnel_episodes'])
        self.totals['tunnel_steps'] += sum(counts['tunnel_steps'])
        self.totals['tunnel_events'] += len(self.events)
        self.totals['overflow_lines'] += overflow
        out['Diag/all/tunnel_events'] = len(self.events)
        out['Diag/all/max_tunnel_step_depth_m'] = self.max_step_depth
        self.last_events = self.events
        self.last_max_tunnel_depth = self.max_step_depth
        self._reset_iteration()
        return out


class TunnelStopRule:
    """Stop rule on tunnelling events (monitoring only): stop if one tunnelling step is deeper than
    ``max_depth``, or if more than ``max_events`` events started within any ``window`` consecutive
    iterations. Events are logged either way."""

    def __init__(self, max_depth=.2, max_events=3, window=100):
        self.max_depth, self.max_events, self.window = max_depth, max_events, window
        self.history = []                # (iteration, events started in it)

    def update(self, iteration, num_events, max_step_depth):
        if num_events:
            self.history.append((iteration, num_events))
        self.history = [(i, n) for i, n in self.history if i > iteration-self.window]
        if max_step_depth > self.max_depth:
            return f'tunnelling deeper than {self.max_depth} m ({max_step_depth:.3f} m) at iteration {iteration}'
        recent = sum(n for _, n in self.history)
        if recent > self.max_events:
            return (f'{recent} tunnelling events within {self.window} iterations (iterations '
                    f'{self.history[0][0]}-{iteration}; limit {self.max_events})')
        return None
