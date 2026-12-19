"""Gait-quality metrics from recorded eval trajectories (logging only; used by scripts/eval_watcher.py).

Inputs per env (numpy, policy steps t, contact substeps s):
- alive   (T,)       the env's episode is still running at step t (state before the step)
- root    (T, 3)     root position (world)
- vel     (T, 2)     root planar velocity (world)
- goal    (3,)       goal position (world; fixed for the episode)
- feet    (T, 2, 3)  left/right foot (ankle roll link) positions (world)
- pitch   (T,)       torso pitch (rad, positive = nose down)
- contact (T*S, 2)   foot contact force > 1 N per physics substep
- ground  (T, 2)     terrain height under each foot (highest surface within +-1 map cell)

Moving part: steps with planar speed > 0.3 m/s and the goal more than 0.5 m away.
Touchdown: a foot in contact after at least 0.02 s in the air (debounces contact chatter).
- speed:        mean velocity component toward the goal over moving steps (m/s)
- step_length:  distance between successive touchdowns of the same foot (m)
- cadence:      touchdowns (both feet) per second of moving time
- clearance:    per swing (lift-off to touchdown), the max height of the foot above the terrain
                under it, minus the foot's median height above the terrain while in contact (m)
- torso_pitch:  mean torso pitch over moving steps (deg)
- two_foot:     fraction of touchdowns with the other foot touching down within 0.05 s
Touchdown-based metrics count only touchdowns at moving steps. Returned as sums and counts so they
can be pooled over the envs of a tile.
"""
import numpy as np

MOVE_SPEED, MOVE_DIST = .3, .5
MIN_AIR_S, PAIR_S = .02, .05
KEYS = ('speed', 'step_length', 'cadence', 'clearance', 'torso_pitch', 'two_foot')


def touchdowns(c, sub_dt, min_air=MIN_AIR_S):
    """Substep indices where a foot lands after at least min_air in the air."""
    out, air = [], 0
    for i, x in enumerate(c):
        if x and i > 0 and air*sub_dt >= min_air:
            out.append(i)
        air = 0 if x else air+1
    return out


def env_sums(alive, root, vel, goal, feet, pitch, contact, ground, dt, sub_dt):
    """Sums and counts for one env; combine with pool() and finish()."""
    T = int(alive.sum())
    S = int(round(dt/sub_dt))
    root, vel, feet, pitch, ground = root[:T], vel[:T], feet[:T], pitch[:T], ground[:T]
    contact = contact[:T*S]
    to_goal = goal[:2]-root[:, :2]
    dist = np.linalg.norm(to_goal, axis=1)
    speed = np.linalg.norm(vel, axis=1)
    moving = (speed > MOVE_SPEED) & (dist > MOVE_DIST)
    toward = np.einsum('ti,ti->t', vel, to_goal/np.maximum(dist, 1e-6)[:, None])
    s = dict(speed=[toward[moving].sum(), moving.sum()], torso_pitch=[np.degrees(pitch[moving]).sum(), moving.sum()],
             step_length=[0., 0], cadence=[0., moving.sum()*dt], clearance=[0., 0], two_foot=[0., 0])
    height = feet[:, :, 2]-ground                                     # (T, 2) foot above terrain
    tds = [touchdowns(contact[:, f], sub_dt) for f in range(2)]
    both = [(i, f) for f in range(2) for i in tds[f]]
    for f in range(2):
        in_contact = contact[::S, f][:T]
        stance = np.median(height[in_contact, f]) if in_contact.any() else np.nan
        prev_td, prev_step = None, None
        for i in tds[f]:
            t = min(i//S, T-1)
            if moving[t]:
                s['cadence'][0] += 1
                other = [j for j, g in both if g != f and abs(j-i)*sub_dt <= PAIR_S]
                s['two_foot'][0] += bool(other); s['two_foot'][1] += 1
                if prev_step is not None:
                    s['step_length'][0] += np.linalg.norm(feet[t, f, :2]-feet[prev_step, f, :2]); s['step_length'][1] += 1
            # swing before this touchdown: from the last lift-off before it
            lifts = [k for k in range(max(prev_td or 0, 1), i) if contact[k-1, f] and not contact[k, f]]
            if lifts and moving[t] and np.isfinite(stance):
                a, b = lifts[-1]//S, max(lifts[-1]//S+1, t)
                s['clearance'][0] += float(np.nanmax(height[a:b+1, f])-stance); s['clearance'][1] += 1
            prev_td, prev_step = i, t
    return s


def pool(sums):
    """Add the sums/counts of several envs."""
    out = {k: [0., 0.] for k in KEYS}
    for s in sums:
        for k in KEYS:
            out[k][0] += float(s[k][0]); out[k][1] += float(s[k][1])
    return out


def finish(s):
    """Means from pooled sums (nan where there is nothing to average)."""
    return {k: (float(s[k][0])/float(s[k][1]) if s[k][1] > 0 else float('nan')) for k in KEYS}


def torso_pitch(q):
    """Pitch (rad) from wxyz quaternions (..., 4); positive = nose down."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arcsin(np.clip(2*(w*y-z*x), -1., 1.))


class TerrainHeight:
    """Highest native terrain surface within +-1 surface-map cell of a point (pits read as their rims)."""

    def __init__(self, terrain):
        top = np.nan_to_num(np.asarray(terrain.surface_map, np.float64), nan=-np.inf)
        pad = np.pad(top, 1, constant_values=-np.inf)
        self.map = np.max([pad[1+a:pad.shape[0]-1+a, 1+b:pad.shape[1]-1+b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
        self.pitch = terrain.surface_pitch
        self.x0, self.y0 = terrain.surface_origin

    def __call__(self, xy):
        i = np.clip(((xy[..., 0]-self.x0)/self.pitch).astype(int), 0, self.map.shape[0]-1)
        j = np.clip(((xy[..., 1]-self.y0)/self.pitch).astype(int), 0, self.map.shape[1]-1)
        h = self.map[i, j]
        return np.where(np.isfinite(h), h, np.nan)
