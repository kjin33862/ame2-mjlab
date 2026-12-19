# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Teacher-only task assembly from the docs/dev_log/PORT.md contract."""
from copy import deepcopy
from dataclasses import dataclass, field
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import MujocoCfg
from mjlab.sensor.builtin_sensor import ObjRef
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1
from ame2_mjlab.terrains.entity import SourceTerrainCfg
from ame2_mjlab.sensors.contacts import all_link_contact_cfg, self_contact_cfgs
from ame2_mjlab.sensors.height_scan import HeightScanSensorCfg
from ame2_mjlab.sensors.acceleration import BodyAccelerationSensorCfg
from ame2_mjlab.mdp.actions import DelayedJointPositionActionCfg
from ame2_mjlab.mdp.commands import GoalCommandCfg
from ame2_mjlab.mdp import observations, rewards, terminations, events, curriculums
from .robot import get_robot_cfg, ACTION_SCALE
from .rl_cfg import run_config
from ame2_mjlab.hfield_contacts import HFIELD_MAX_CONTACTS


@dataclass(kw_only=True)
class Ame2EnvCfg(ManagerBasedRlEnvCfg):
    ame2_corruption: bool = True
    ame2_schedules: bool = True
    ame2_pair_cfgs: dict = field(default_factory=dict)
    ame2_broadphase: str | None = 'NXN'       # simulator setting; None keeps the backend's automatic choice
    ame2_broadphase_filter: tuple = ('PLANE', 'SPHERE', 'AABB')
    ame2_hfield_max_contacts: int | None = HFIELD_MAX_CONTACTS   # backend default 50 drops contacts (parity.md)
    ame2_static_pairs: bool = False           # build the pair table without static terrain-terrain pairs (static_pairs.py)


def make_env_cfg(profile='source', *, play=False, smoke_fixture=None):
    run = run_config(profile)
    terrain = deepcopy(AME2_TERRAINS_CFG_G1)
    num_envs = run.num_envs
    if play:
        num_envs = 50
        terrain.num_rows = terrain.num_cols = 2
        terrain.difficulty_range = (.93, .93)
        stone = terrain.sub_terrains['stones']; stone.proportion = 1.
        terrain.sub_terrains = {'stones': stone}
    pairs = self_contact_cfgs()
    actor_scan = HeightScanSensorCfg(name='height_scanner', frame=ObjRef('body', 'pelvis', 'robot'),
                                     drift_range=(0., 0.) if play else (-.04, .04))
    critic_scan = HeightScanSensorCfg(name='height_scanner_critic', frame=ObjRef('body', 'pelvis', 'robot'), drift_range=(0., 0.))
    sensors = (all_link_contact_cfg(), actor_scan, critic_scan, BodyAccelerationSensorCfg(name='body_accel'),
               *(sensor for values in pairs.values() for sensor in values))
    event_cfg = {'reset_robot': EventTermCfg(func=events.reset_robot, mode='reset'),
                 'assistive_noop': EventTermCfg(func=events.reset_assistive_force, mode='reset')}
    if not play:
        event_cfg['startup'] = EventTermCfg(func=events.startup_randomization, mode='startup')
    return Ame2EnvCfg(seed=42, decimation=4, episode_length_s=16.,
        scene=SceneCfg(num_envs=num_envs, env_spacing=2.5,
            terrain=SourceTerrainCfg(source_cfg=terrain, smoke_fixture=smoke_fixture,
                                      textures=(), materials=(), max_init_terrain_level=5),
            entities={'robot': get_robot_cfg()}, sensors=sensors),
        sim=SimulationCfg(nconmax=256, njmax=2048, contact_sensor_maxmatch=512, mujoco=MujocoCfg(timestep=.005, disableflags=('sensor', 'spring'))),
        observations={name: ObservationGroupCfg(terms={name: ObservationTermCfg(func=fn)})
                      for name, fn in [('teacher_prop', observations.teacher_prop),
                                       ('teacher_mapping', observations.teacher_mapping), ('critic', observations.critic)]},
        actions={'joint_pos': DelayedJointPositionActionCfg(entity_name='robot', actuator_names=('.*',),
                    scale=ACTION_SCALE, use_default_offset=True, delay_range=(0, 0) if play else (0, 1))},
        commands={'base_pose': GoalCommandCfg(cone_degrees=45.)},
        rewards={name: RewardTermCfg(func=rewards.component_rate, weight=weight, params={'index': i})
                 for i, (name, weight) in enumerate(rewards.REWARD_SPECS)},
        terminations={name: TerminationTermCfg(func=terminations.termination, params={'index': i}, time_out=i == 0)
                      for i, name in enumerate(terminations.TERMINATION_NAMES)},
        curriculum={'terrain': CurriculumTermCfg(func=curriculums.terrain_curriculum)},
        events=event_cfg, ame2_corruption=not play, ame2_schedules=not play, ame2_pair_cfgs=pairs)
