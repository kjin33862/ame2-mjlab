"""Local force aggregation for rigid and zero-thickness terrain contacts.

Uses the pinned backend's contact-force decoder. A flex/triangle contact has a
negative terrain geom ID; map that side to world instead of indexing geom[-1].
No backend files or installed modules are patched.
"""
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5


@wp.kernel
def _accumulate(
    cone: int, geom_body: wp.array(dtype=int), lookup: wp.array(dtype=int),
    frame: wp.array(dtype=wp.mat33), friction: wp.array(dtype=vec5), dim: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i), address: wp.array2d(dtype=int), world: wp.array(dtype=int),
    efc_force: wp.array2d(dtype=float), njmax: int, nacon: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec2i),
    forces: wp.array2d(dtype=wp.vec3), counts: wp.array2d(dtype=int), pair_forces: wp.array2d(dtype=wp.vec3),
):
    i = wp.tid()
    if i >= nacon[0]:
        return
    w = world[i]
    a = int(-1)
    b = int(-1)
    if geom[i][0] >= 0:
        a = lookup[geom_body[geom[i][0]]]
    if geom[i][1] >= 0:
        b = lookup[geom_body[geom[i][1]]]
    force = wp.spatial_top(contact_force_fn(cone, frame, friction, dim, address, efc_force, njmax, nacon, w, i, True))
    # The decoded contact force acts on the second side of the contact.
    if a >= 0:
        wp.atomic_add(forces, w, a, -force)
        wp.atomic_add(counts, w, a, 1)
    if b >= 0:
        wp.atomic_add(forces, w, b, force)
        wp.atomic_add(counts, w, b, 1)
    for p in range(pairs.shape[0]):
        pair = pairs[p]
        if a == pair[0] and b == pair[1]:
            wp.atomic_add(pair_forces, w, p, -force)
        elif b == pair[0] and a == pair[1]:
            wp.atomic_add(pair_forces, w, p, force)


class ContactBank:
    def __init__(self, robot):
        self.robot = robot
        self.pairs = []
        self.initialized = False

    def initialize(self, mj_model, model, data, device):
        if self.initialized:
            return
        self.model, self.data, self.device = model, data, device
        names = self.robot.body_names
        lookup = np.full(mj_model.nbody, -1, dtype=np.int32)
        for i, name in enumerate(names):
            lookup[mj_model.body('robot/'+name).id] = i
        self.lookup = wp.array(lookup, dtype=int, device=device)
        self.pair_ids = wp.array(np.asarray(self.pairs, dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i, device=device)
        n = data.time.shape[0]
        self.forces = wp.zeros((n, len(names)), dtype=wp.vec3, device=device)
        self.counts = wp.zeros((n, len(names)), dtype=int, device=device)
        self.pair_forces = wp.zeros((n, len(self.pairs)), dtype=wp.vec3, device=device)
        self.initialized = True

    def refresh(self):
        self.forces.zero_(); self.counts.zero_(); self.pair_forces.zero_()
        m, d = self.model.struct, self.data.struct
        wp.launch(_accumulate, dim=d.naconmax, device=self.device,
            inputs=[int(m.opt.cone), m.geom_bodyid, self.lookup,
                    d.contact.frame, d.contact.friction, d.contact.dim, d.contact.geom,
                    d.contact.efc_address, d.contact.worldid, d.efc.force, d.njmax, d.nacon,
                    self.pair_ids, self.forces, self.counts, self.pair_forces])
