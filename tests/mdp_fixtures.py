from types import SimpleNamespace as NS
import ast
import torch
import numpy as np
from source_fixtures import A, blob
from ame2_mjlab.mdp.state import State
from ame2_mjlab.tasks.g1.robot import nominal_layout
from mjlab.utils.lab_api.math import quat_apply_inverse


def synthetic_state(n=32):
    torch.manual_seed(771)
    layout = nominal_layout()
    b = len(layout.body_names)
    rand = lambda *size: torch.randn(n, *size)
    quat = rand(4); quat /= quat.norm(dim=-1, keepdim=True)
    bodyq = rand(b, 4); bodyq /= bodyq.norm(dim=-1, keepdim=True)
    bodyq[:, 0] = quat
    gravity = quat_apply_inverse(quat, torch.tensor([0., 0., -1.]).expand(n, 3))
    default = torch.tensor(layout.default_joint_pos, dtype=torch.float32).expand(n, -1)
    goal = rand(4); goal[::2, :2] *= .1
    contacts = rand(4, b, 3)*400
    contacts[:4] = 0.
    return State(layout, rand(3), quat, rand(3), rand(3), rand(b, 3), rand(b, 3)*4, bodyq,
                 gravity, default+rand(29)*2, rand(29)*50, rand(29)*20, rand(29)*100,
                 default, torch.zeros(n, 29), rand(29), rand(29), goal,
                 torch.linspace(0, 800, n).long(), contacts,
                 torch.rand(n, b)*.05, torch.rand(n, b) > .5, rand(b, 3)*70,
                 rand(390)*.01, {g: torch.rand(n, 4)*2 for g in ('knee', 'torso', 'ankle')},
                 torch.rand(n, 4) > .5, torch.arange(n)%4 == 0)


class Selection:
    def __init__(self, name='robot', body_ids=None, joint_ids=None, **kwargs):
        self.name = name
        self.body_ids = [] if body_ids is None else body_ids
        self.joint_ids = slice(None) if joint_ids is None else joint_ids


def source_module(file):
    import mjlab.utils.lab_api.math as math_utils
    text = blob(A, '34b6fe9', 'ame2/ame2/tasks/mdp/'+file+'.py')
    tree = ast.parse(text)
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    namespace = dict(torch=torch, np=np, SceneEntityCfg=Selection, ManagerTermBase=object,
                     wrap_to_pi=math_utils.wrap_to_pi, quat_apply_inverse=math_utils.quat_apply_inverse,
                     yaw_quat=math_utils.yaw_quat, math_utils=math_utils)
    exec('from __future__ import annotations', namespace)
    # Future flags must apply to this separately compiled AST as well.
    import __future__
    exec(compile(ast.Module(nodes, type_ignores=[]), '<AME-2 pure source fixture>', 'exec',
                 flags=__future__.annotations.compiler_flag), namespace)
    return NS(**namespace)


def source_env(s):
    n, b = len(s.q), len(s.layout.body_names)
    data = NS(root_pos_w=s.root_position, root_quat_w=s.root_quat, root_lin_vel_b=s.root_velocity_b,
              root_ang_vel_b=s.root_ang_velocity_b, projected_gravity_b=s.gravity,
              body_lin_vel_w=s.body_velocity_w, body_ang_vel_w=s.body_ang_velocity_w,
              body_link_quat_w=s.body_quat, joint_pos=s.q, joint_vel=s.qd, joint_acc=s.qdd,
              applied_torque=s.torque, default_joint_pos=s.default_q, default_joint_vel=s.default_qd,
              joint_pos_limits=torch.tensor(s.layout.hard_limits, dtype=torch.float32).expand(n, -1, -1),
              default_mass=torch.tensor(s.layout.masses, dtype=torch.float32).expand(n, -1),
              body_names=s.layout.body_names, GRAVITY_VEC_W=s.gravity.new_tensor([0., 0., -1.]).expand(n, -1))
    actuator = NS(joint_indices=list(range(29)), velocity_limit=torch.tensor(s.layout.velocity_limits, dtype=torch.float32),
                  effort_limit=torch.tensor(s.layout.effort_limits, dtype=torch.float32))
    asset = NS(data=data, body_names=s.layout.body_names, actuators={'all': actuator})
    contact = NS(data=NS(net_forces_w_history=s.contacts, net_forces_w=s.contacts[:, 0],
                          current_contact_time=s.contact_time), cfg=NS(track_air_time=True),
                 body_names=s.layout.body_names, compute_first_contact=lambda dt: s.first_contact)
    accel = NS(_asset=asset, data=NS(acc_w=s.acceleration))
    scanner = NS(data=NS(ray_hits_w=torch.cat((torch.zeros(n, 390, 2), s.raw_heights[..., None]), -1),
                       pos_w=torch.zeros(n, 3)))
    sensors = {'contact_forces': contact, 'body_accel': accel, 'height_scanner_critic': scanner}
    for group in ('knee', 'torso', 'ankle'):
        f = torch.zeros(n, 4, 1, 1, 3)
        f[:, :, 0, 0, 0] = s.pair_sums[group]
        sensors['self_col_'+group] = NS(data=NS(force_matrix_w_history=f))
    class Scene(dict):
        pass
    scene = Scene(robot=asset, **sensors); scene.sensors = sensors
    terms = {f'early_{i}': s.early_terms[:, i] for i in range(4)}
    env = NS(scene=scene, num_envs=n, device='cpu', step_dt=.02, max_episode_length=800,
             episode_length_buf=s.steps, command_manager=NS(get_command=lambda name: s.goal),
             action_manager=NS(action=s.action, prev_action=s.prev_action),
             termination_manager=NS(time_outs=s.time_out, get_term=lambda name: terms[name]),
             _ame2_body_lin_acc_debug_printed=True)
    return env
