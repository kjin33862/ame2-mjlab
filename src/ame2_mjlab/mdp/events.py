# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Source reset/startup distributions on mjlab's nominal model fields."""
import torch
from mjlab.managers.event_manager import requires_model_fields, RecomputeLevel
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul


def reset_samples(default_root, origins, default_q, soft_limits, yaw_limit):
    root = default_root.clone()
    pose = torch.zeros((len(root), 6), device=root.device)
    ranges = root.new_tensor([[-.2, .2], [-.2, .2], [0., 0.], [0., 0.], [0., 0.], [-yaw_limit, yaw_limit]])
    pose[:] = ranges[:, 0]+torch.rand_like(pose)*(ranges[:, 1]-ranges[:, 0])
    root[:, :3] += origins+pose[:, :3]
    delta = quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5])
    root[:, 3:7] = quat_mul(root[:, 3:7], delta)
    root[:, 7:13] += torch.empty_like(root[:, 7:13]).uniform_(-.5, .5)
    q = default_q*torch.empty_like(default_q).uniform_(.5, 1.5)
    return root, q.clamp(soft_limits[..., 0], soft_limits[..., 1]), torch.zeros_like(q)


@requires_model_fields('body_ipos')
def reset_robot(env, env_ids):
    robot = env.scene['robot']
    d = robot.data
    root, q, qd = reset_samples(d.default_root_state[env_ids], env.scene.env_origins[env_ids],
                               d.default_joint_pos[env_ids], d.soft_joint_pos_limits[env_ids],
                               env.ame2_schedule['yaw_limit'])
    # Isaac write_root_velocity_to_sim means COM velocity; mjlab
    # write_root_state_to_sim would instead interpret it as link velocity.
    robot.write_root_link_pose_to_sim(root[:, :7], env_ids=env_ids)
    robot.write_root_com_velocity_to_sim(root[:, 7:13], env_ids=env_ids)
    robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)


@requires_model_fields('geom_friction', 'body_mass', 'body_inertia', 'body_ipos',
                       'actuator_gainprm', 'actuator_biasprm', 'dof_armature',
                       recompute=RecomputeLevel.set_const)
def startup_randomization(env, env_ids):
    robot = env.scene['robot']
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    m = env.sim.model
    default = env.sim.get_default_field
    ids = env_ids[:, None]
    # Source samples a shared 64-entry static/dynamic/restitution table and
    # independent bucket IDs for all robot geoms and environments. MuJoCo uses
    # the dynamic coefficient as its single sliding coefficient; keep both
    # source coefficients in metadata so this backend approximation is explicit.
    if not hasattr(env, 'ame2_material_buckets'):
        ranges = torch.tensor([[.3, 1.], [.3, 1.], [0., 0.]], device=env.device)
        env.ame2_material_buckets = ranges[:, 0]+torch.rand(64, 3, device=env.device)*(ranges[:, 1]-ranges[:, 0])
    geoms = robot.indexing.geom_ids
    bucket_ids = torch.randint(0, 64, (len(env_ids), len(geoms)), device=env.device)
    m.geom_friction[ids, geoms, 0] = env.ame2_material_buckets[bucket_ids, 1]
    torso = robot.indexing.body_ids[robot.body_names.index('torso_link')]
    mass = default('body_mass')[torso]
    new_mass = (mass+torch.empty(len(env_ids), device=env.device).uniform_(-1., 3.)).clamp_min(1e-6)
    m.body_mass[env_ids, torso] = new_mass
    m.body_inertia[env_ids, torso] = default('body_inertia')[torso]*(new_mass/mass)[:, None]
    widths = torch.tensor([.02, .02, .04], device=env.device)
    m.body_ipos[env_ids, torso] = default('body_ipos')[torso]+(torch.rand(len(env_ids), 3, device=env.device)*2-1)*widths
    controls = robot.indexing.ctrl_ids
    kp = torch.empty(len(env_ids), len(controls), device=env.device).uniform_(.85, 1.15)
    kd = torch.empty_like(kp).uniform_(.85, 1.15)
    m.actuator_gainprm[ids, controls, 0] = default('actuator_gainprm')[controls, 0]*kp
    m.actuator_biasprm[ids, controls, 1] = default('actuator_biasprm')[controls, 1]*kp
    m.actuator_biasprm[ids, controls, 2] = default('actuator_biasprm')[controls, 2]*kd
    dofs = robot.indexing.joint_v_adr
    armature_scale = torch.empty(len(env_ids), len(dofs), device=env.device).uniform_(.85, 1.15)
    m.dof_armature[ids, dofs] = default('dof_armature')[dofs]*armature_scale


def reset_assistive_force(env, env_ids):
    # Effective source no-op: the teacher never creates assistive_force.
    if not hasattr(env, 'assistive_force'):
        return
    env.assistive_force[env_ids] = 0.
