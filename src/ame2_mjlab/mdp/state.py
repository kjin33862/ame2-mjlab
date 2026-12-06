"""Explicit simulator boundary for pure AME-2 kernels."""
from dataclasses import dataclass
import re
import torch


@dataclass
class State:
    layout: object
    root_position: torch.Tensor
    root_quat: torch.Tensor
    root_velocity_b: torch.Tensor
    root_ang_velocity_b: torch.Tensor
    body_velocity_w: torch.Tensor
    body_ang_velocity_w: torch.Tensor
    body_quat: torch.Tensor
    gravity: torch.Tensor
    q: torch.Tensor
    qd: torch.Tensor
    qdd: torch.Tensor
    torque: torch.Tensor
    default_q: torch.Tensor
    default_qd: torch.Tensor
    action: torch.Tensor
    prev_action: torch.Tensor
    goal: torch.Tensor
    steps: torch.Tensor
    contacts: torch.Tensor  # [B,history,body,xyz], in asset body order
    contact_time: torch.Tensor
    first_contact: torch.Tensor
    acceleration: torch.Tensor
    raw_heights: torch.Tensor
    pair_sums: dict[str, torch.Tensor]  # [B,history], sum of pair norms
    early_terms: torch.Tensor
    time_out: torch.Tensor
    dt: float = .02
    max_steps: int = 800

    @property
    def time_left(self):
        return (self.max_steps-self.steps)*self.dt

    def bodies(self, pattern):
        from ame2_mjlab.tasks.g1.robot import BODY_ALIASES
        # Preserve selectors on merged source bodies, counting a parent once.
        return [i for i, name in enumerate(self.layout.body_names)
                if re.fullmatch(pattern, name) or any(target == name and re.fullmatch(pattern, alias)
                   for alias, target in BODY_ALIASES.items())]

    def joints(self, pattern):
        return [i for i, name in enumerate(self.layout.joint_names) if re.fullmatch(pattern, name)]

    @property
    def feet(self):
        return self.layout.body_ids(('left_ankle_roll_link', 'right_ankle_roll_link'))
