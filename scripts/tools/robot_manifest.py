"""Inspect the pinned mjlab asset on CPU; never copies or edits the asset."""
from __future__ import annotations

import json
import re
from importlib.metadata import version
from pathlib import Path


def build_manifest():
    import mujoco
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE, get_g1_robot_cfg
    from mjlab.entity import Entity

    robot = Entity(get_g1_robot_cfg())
    model = robot.compile()
    joints = []
    for name in robot.joint_names:
        j = model.joint(name).id
        a = next(i for i in range(model.nu) if model.actuator_trnid[i, 0] == j)
        scale = [v for pattern, v in G1_ACTION_SCALE.items() if re.fullmatch(pattern, name)]
        assert len(scale) == 1
        joints.append(dict(name=name, axis=model.jnt_axis[j].tolist(),
                           hard_limits=model.jnt_range[j].tolist(),
                           default_position=float(model.key_qpos[0, model.jnt_qposadr[j]]),
                           stiffness=float(model.actuator_gainprm[a, 0]),
                           damping=float(-model.actuator_biasprm[a, 2]),
                           effort_limit=float(model.actuator_forcerange[a, 1]),
                           armature=float(model.dof_armature[model.jnt_dofadr[j]]),
                           action_scale=scale[0]))
    bodies = [dict(name=n, mass=float(model.body(n).mass[0])) for n in robot.body_names]
    contact_names = [b['name'] for b in bodies if b['mass'] > .1 and not re.search('imu|d435|mid360', b['name'], re.I)]
    assert len(joints) == 29
    return dict(dependencies={n: version(n) for n in ('mjlab', 'mujoco', 'mujoco-warp', 'warp-lang', 'torch', 'rsl-rl-lib', 'tensordict')},
                joints=joints, bodies=bodies, critic_contact_bodies=contact_names,
                critic_dimension=491+len(contact_names),
                aliases={'base':'pelvis', 'pelvis_contour_link':'pelvis', 'head_link':'torso_link'})


if __name__ == '__main__':
    Path('docs/robot_manifest.json').write_text(json.dumps(build_manifest(), indent=2)+'\n')
