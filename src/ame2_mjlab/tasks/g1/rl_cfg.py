# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Source teacher settings with the two explicitly requested resource profiles.

Lab's 1024 envs were measured on the RTX 2080 Ti (11 GB) in stage 8.
The profiles differ only in environment count, iteration count and save interval.
"""
from dataclasses import asdict, dataclass, field, replace
from ame2_mjlab.learning.ppo import PPOCfg


@dataclass(frozen=True)
class RunConfig:
    num_envs: int = 4096
    max_iterations: int = 5000
    seed: int = 42
    num_steps_per_env: int = 24
    save_interval: int = 2000
    experiment_name: str = 'ame2'
    logger: str = 'tensorboard'
    clip_actions: float = 100.
    algorithm: PPOCfg = field(default_factory=PPOCfg)
    actor_prop_dim: int = 100
    actor_map_shape: tuple[int, int, int] = (26, 15, 3)
    action_dim: int = 29
    num_experts: int = 16
    reward_heads: int = 23
    observation_normalization: bool = False

    def to_dict(self):
        return asdict(self)


SOURCE = RunConfig()
# Resource settings only: env count, update count and checkpoint cadence (500, so a crash
# near the 11 GB limit loses at most 500 updates). Learning settings are identical to SOURCE.
LAB = replace(SOURCE, num_envs=1024, max_iterations=10000, save_interval=500)
LAB_ENV_COUNT_STATUS = ('MEASURED: 1024 environments on RTX 2080 Ti 11 GB with --micro-batches 4, '
                        'peak process VRAM 10294 MiB, 15.9 s per iteration (stage 8)')


def run_config(profile='source'):
    if profile == 'source': return SOURCE
    if profile == 'lab': return LAB
    raise ValueError(f'Unknown run profile: {profile}')


# Registry metadata is compatible with mjlab's runner configuration interface.
# Use the local CLI wrappers because mjlab's stock CLI hardcodes its env class.
from mjlab.rl.config import RslRlBaseRunnerCfg


@dataclass
class TeacherRunnerCfg(RslRlBaseRunnerCfg):
    class_name: str = 'ame2_mjlab.learning.runner:TeacherRunner'
    device: str = 'cuda:0'
    max_iterations: int = 5000
    save_interval: int = 2000
    experiment_name: str = 'ame2'
    logger: str = 'tensorboard'
    clip_actions: float = 100.
    algorithm: PPOCfg = field(default_factory=PPOCfg)
    obs_groups: dict = field(default_factory=lambda: {'actor': ('teacher_mapping', 'teacher_prop'), 'critic': ('critic',)})


def registry_rl_cfg(profile='source'):
    return TeacherRunnerCfg(max_iterations=run_config(profile).max_iterations)
