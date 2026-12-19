"""Select and map the pinned mjlab G1; nominal assets and gains remain external."""
from dataclasses import dataclass
from functools import lru_cache
import re
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1
from mjlab.entity import Entity

get_robot_cfg = g1.get_g1_robot_cfg
ACTION_SCALE = g1.G1_ACTION_SCALE
BODY_ALIASES = {'base': 'pelvis', 'pelvis_contour_link': 'pelvis', 'head_link': 'torso_link'}


@dataclass(frozen=True)
class RobotLayout:
    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    masses: np.ndarray
    default_joint_pos: np.ndarray
    hard_limits: np.ndarray
    effort_limits: np.ndarray
    velocity_limits: np.ndarray
    action_scale: np.ndarray
    axes: np.ndarray
    default_root_height: float

    @property
    def contact_names(self):
        return tuple(n for n, m in zip(self.body_names, self.masses)
                     if m > .1 and not re.search('imu|d435|mid360', n, re.I))

    @property
    def critic_dim(self):
        return 491+len(self.contact_names)

    def body_ids(self, names):
        return [self.body_names.index(BODY_ALIASES.get(n, n)) for n in names]


@lru_cache(maxsize=1)
def nominal_layout():
    robot = Entity(get_robot_cfg())
    model = robot.compile()
    names = robot.joint_names
    assert len(names) == 29
    ids = [model.joint(n).id for n in names]
    act = [next(i for i in range(model.nu) if model.actuator_trnid[i, 0] == j) for j in ids]
    velocities, scales = [], []
    for n in names:
        family = ('4010' if re.search('wrist_(pitch|yaw)', n) else
                  '7520_22' if re.search('hip_roll|knee', n) else
                  '7520_14' if re.search('hip_pitch|hip_yaw|waist_yaw', n) else '5020')
        velocities.append(getattr(g1, 'ACTUATOR_'+family).velocity_limit)
        matching = [v for p, v in ACTION_SCALE.items() if re.fullmatch(p, n)]
        assert len(matching) == 1, n
        scales.append(matching[0])
    return RobotLayout(tuple(names), tuple(robot.body_names),
        np.array([model.body(n).mass[0] for n in robot.body_names]),
        model.key_qpos[0, model.jnt_qposadr[ids]].copy(), model.jnt_range[ids].copy(),
        model.actuator_forcerange[act, 1].copy(), np.array(velocities), np.array(scales),
        model.jnt_axis[ids].copy(), float(model.key_qpos[0, 2]))
