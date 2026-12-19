# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Name/axis-based 29-joint reflection; augmentation belongs to critic only."""
import torch
import numpy as np


def counterpart(name):
    return name.replace('left_', 'RIGHT_').replace('right_', 'left_').replace('RIGHT_', 'right_')


class CriticReflection:
    def __init__(self, layout):
        self.layout = layout
        names = layout.joint_names
        self.permutation = [names.index(counterpart(n)) for n in names]
        reflected_axes = layout.axes*np.array([-1., 1., -1.])
        alignment = (reflected_axes*layout.axes[self.permutation]).sum(1)
        if not np.allclose(np.abs(alignment), 1.):
            raise ValueError('Joint reflection axes are not aligned')
        self.sign = np.sign(alignment)
        contact = layout.contact_names
        self.contact_permutation = [contact.index(counterpart(n)) for n in contact]
        np.testing.assert_allclose(layout.default_joint_pos,
                                   layout.default_joint_pos[self.permutation]*self.sign)

    def __call__(self, obs):
        if obs.shape[-1] != self.layout.critic_dim:
            raise ValueError('Critic dimension/body manifest mismatch')
        out = obs.clone()
        out[..., 1] *= -1
        out[..., 3] *= -1
        out[..., 5] *= -1
        out[..., 7] *= -1
        sign = obs.new_tensor(self.sign)
        for offset in (9, 38, 67):
            out[..., offset:offset+29] = obs[..., offset:offset+29][..., self.permutation]*sign
        out[..., 97] *= -1
        out[..., 98] *= -1
        b = len(self.contact_permutation)
        out[..., 101:101+b] = obs[..., 101:101+b][..., self.contact_permutation]
        out[..., 101+b:] = obs[..., 101+b:].reshape(*obs.shape[:-1], 26, 15).flip(-1).flatten(-2)
        return out
