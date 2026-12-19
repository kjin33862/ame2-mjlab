"""Resource scaling: the source's training sequence compressed into the run's horizon (docs/parity.md).

Single rule: whatever the source ties to training progress is matched per fraction of training.
The source (4096 envs x 5000 iterations) has two such quantities:

- the yaw / goal-cone / map-noise curricula ramp over 24*2000 per-env steps, i.e. over the first
  2000 of 5000 iterations (40 % of training). Here they ramp over 40 % of ``max_iterations``
  (24 * 0.4 * max_iterations per-env steps), independent of the env count;
- the entropy coefficient decays by 0.9999 per update over 5000 updates (0.004 -> 0.002426). Over
  M updates the per-update factor 0.9999**(5000/M) ends at the same value.

At 5000 iterations (24 steps per env per iteration) both return exactly the source values,
whatever the env count.
"""
from dataclasses import replace

SOURCE_MAX_ITERATIONS = 5000
SOURCE_STEPS_PER_ENV = 24
SOURCE_SCHEDULE_STEPS = 24*2000          # per-env steps (source CurriculumCfg max_steps)


def schedule_steps(max_iterations, num_steps_per_env=SOURCE_STEPS_PER_ENV):
    """Per-env steps over which the yaw / goal-cone / map-noise schedules ramp: the same fraction
    of training as the source (2000 / 5000 iterations)."""
    if max_iterations == SOURCE_MAX_ITERATIONS and num_steps_per_env == SOURCE_STEPS_PER_ENV:
        return SOURCE_SCHEDULE_STEPS
    fraction = SOURCE_SCHEDULE_STEPS/(SOURCE_STEPS_PER_ENV*SOURCE_MAX_ITERATIONS)   # 0.4
    return fraction*max_iterations*num_steps_per_env


def entropy_decay(base_decay, max_iterations):
    """Per-update entropy decay so that ``max_iterations`` updates decay as much as the source's 5000."""
    if max_iterations == SOURCE_MAX_ITERATIONS:
        return base_decay
    return base_decay**(SOURCE_MAX_ITERATIONS/max_iterations)


def scaled_algorithm_cfg(algorithm_cfg, max_iterations):
    """PPOCfg with the entropy decay scaled to the run's horizon (other fields unchanged)."""
    return replace(algorithm_cfg, ent_coef_decay=entropy_decay(algorithm_cfg.ent_coef_decay, max_iterations))
