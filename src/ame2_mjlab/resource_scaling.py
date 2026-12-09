"""Resource scaling: keep the source's schedules when the env count / horizon differ (docs/parity.md).

The source (4096 envs x 5000 iterations) keys two things to training progress that change meaning
when the env count and iteration count change:

- the yaw / goal-cone / map-noise curricula ramp over 24*2000 per-env steps (env.common_step_counter
  counts env steps, not samples), i.e. over 2000*24*4096 = 196.6M samples. At N envs the same
  sample count is reached after 24*2000*4096/N per-env steps;
- the entropy coefficient decays by 0.9999 per update over 5000 updates (0.004 -> 0.00243). Over
  M updates the per-update factor 0.9999**(5000/M) ends at the same value.

At 4096 envs x 5000 iterations both functions return exactly the source values.
"""
from dataclasses import replace

SOURCE_NUM_ENVS = 4096
SOURCE_MAX_ITERATIONS = 5000
SOURCE_SCHEDULE_STEPS = 24*2000          # per-env steps (source CurriculumCfg max_steps)


def schedule_steps(num_envs):
    """Per-env steps over which the yaw / goal-cone / map-noise schedules ramp at ``num_envs``."""
    if num_envs == SOURCE_NUM_ENVS:
        return SOURCE_SCHEDULE_STEPS
    return SOURCE_SCHEDULE_STEPS*SOURCE_NUM_ENVS/num_envs


def entropy_decay(base_decay, max_iterations):
    """Per-update entropy decay so that ``max_iterations`` updates decay as much as the source's 5000."""
    if max_iterations == SOURCE_MAX_ITERATIONS:
        return base_decay
    return base_decay**(SOURCE_MAX_ITERATIONS/max_iterations)


def scaled_algorithm_cfg(algorithm_cfg, max_iterations):
    """PPOCfg with the entropy decay scaled to the run's horizon (other fields unchanged)."""
    return replace(algorithm_cfg, ent_coef_decay=entropy_decay(algorithm_cfg.ent_coef_decay, max_iterations))
