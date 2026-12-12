"""Optional swing foot-clearance penalty (off by default; ``--foot-clearance-weight``).

Reused from ame_mjlab's AR025 task (``src/ame/mdp/swing.py``: mjlab's ``feet_clearance`` made
one-sided by ``one_sided_clearance``)::

    cost = sum_feet max(0, 0.10 - h) * |v_xy(foot)|

``h`` is the foot site's height above the terrain under it and ``v_xy`` the site's horizontal speed,
so a planted foot costs nothing and a foot dragged or swung low costs most. AR025 read ``h`` from a
per-foot ray ring (radius 0.03 m, the closest terrain point). Here no sensor is added to the scene:
the terrain under a foot is the highest valid hit of the critic height scan (8 cm grid, no drift)
within :data:`FOOT_RADIUS` of the foot site. A foot outside the scan or over a void (no hit) costs
nothing, as a miss did in AR025 (its 1 m max distance).

This term is not part of AME-2. The runner appends it as one extra reward component
``foot_clearance`` (``weight * cost * dt``, its own critic value head) after the 23 AME-2 terms.
Envs that terminated on the step get 0, because their state is already the next episode's.
"""
from __future__ import annotations

import torch

FOOT_SITES = ('left_foot', 'right_foot')
TARGET_HEIGHT = 0.10
FOOT_RADIUS = 0.06
"""m: the 8 cm scan grid always has a hit point within 0.057 m of a point inside it."""
CLEARANCE_NAME = 'foot_clearance'


def ground_under(points_xy, hit_pos_w, valid, radius=FOOT_RADIUS):
    """``points_xy [B, F, 2]``, ``hit_pos_w [B, R, 3]``, ``valid [B, R]`` -> ``[B, F]`` highest valid hit
    z within ``radius`` (xy) of each point; NaN where there is none."""
    d = (hit_pos_w[:, None, :, :2]-points_xy[:, :, None, :]).norm(dim=-1)        # [B, F, R]
    near = (d <= radius) & valid[:, None, :]
    z = torch.where(near, hit_pos_w[:, None, :, 2], torch.full_like(d, -torch.inf)).amax(-1)
    return torch.where(torch.isfinite(z), z, torch.full_like(z, torch.nan))


def clearance_cost(foot_z, foot_vel_xy, ground_z, target=TARGET_HEIGHT):
    """``[B, F]`` foot heights / ground heights (NaN = none) and ``[B, F, 2]`` velocities -> ``[B]``
    AR025's one-sided cost ``sum max(0, target - h) |v_xy|``."""
    h = foot_z-ground_z
    err = torch.clamp(target-h, min=0.0)
    err = torch.where(torch.isnan(ground_z), torch.zeros_like(err), err)
    return (err*foot_vel_xy.norm(dim=-1)).sum(-1)


class FootClearance:
    """Reads the env after ``env.step``; :meth:`component` returns the weighted reward component."""

    def __init__(self, env, weight, scanner='height_scanner_critic'):
        raw = getattr(env, 'unwrapped', env)
        self.env, self.weight, self.scanner = raw, float(weight), scanner
        self.dt = float(raw.step_dt)
        self.robot = raw.scene['robot']
        names = list(self.robot.site_names)
        self.site_ids = [names.index(n) for n in FOOT_SITES]
        self._stats = dict(cost=0.0, n=0)

    @torch.no_grad()
    def cost(self):
        d = self.robot.data
        scan = self.env.scene[self.scanner].data
        pos = d.site_pos_w[:, self.site_ids]
        vel = d.site_lin_vel_w[:, self.site_ids, :2]
        ground = ground_under(pos[..., :2], scan.hit_pos_w, scan.distances >= 0)
        return clearance_cost(pos[..., 2], vel, ground)

    @torch.no_grad()
    def component(self, dones):
        c = self.cost()*(~dones.to(self.env.device).bool()).float()
        self._stats['cost'] += c.mean().item(); self._stats['n'] += 1
        return self.weight*c*self.dt

    def scalars(self):
        st = self._stats
        out = {'Clearance/cost_rate': st['cost']/st['n']} if st['n'] else {}
        out['Clearance/penalty_per_s'] = self.weight*out.get('Clearance/cost_rate', 0.0)
        self._stats = dict(cost=0.0, n=0)
        return out
