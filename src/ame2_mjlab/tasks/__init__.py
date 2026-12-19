"""Register the assembled teacher tasks with mjlab's task registry."""
from mjlab.tasks.registry import register_mjlab_task
from ame2_mjlab.learning.runner import TeacherRunner
from .g1.env_cfg import make_env_cfg
from .g1.rl_cfg import registry_rl_cfg

for _name, _profile in (('Ame2-G1', 'source'), ('Ame2-G1-Lab', 'lab')):
    register_mjlab_task(_name, make_env_cfg(_profile), make_env_cfg(_profile, play=True),
                       registry_rl_cfg(_profile), runner_cls=TeacherRunner)
