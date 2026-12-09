"""Resource scaling: 4096 envs x 5000 iterations reproduces the source values exactly."""
import math
import unittest

from ame2_mjlab.learning.ppo import PPOCfg
from ame2_mjlab.mdp.curriculums import schedule
from ame2_mjlab.resource_scaling import entropy_decay, scaled_algorithm_cfg, schedule_steps


def entropy_after(cfg, updates):
    coef = cfg.entropy_coef
    for _ in range(updates):                       # PPO.update: one decay per update, floored
        coef = max(cfg.min_ent_coef, coef*cfg.ent_coef_decay)
    return coef


class ScheduleScalingTest(unittest.TestCase):
    def test_source_env_count_gives_source_schedule(self):
        self.assertEqual(schedule_steps(4096), 24*2000)
        self.assertEqual(schedule(24*2000, 4096), dict(yaw_limit=math.pi, cone_degrees=45., map_z_noise=.05))
        half = schedule(24*1000, 4096)
        self.assertAlmostEqual(half['yaw_limit'], math.pi/2)
        self.assertAlmostEqual(half['cone_degrees'], 27.5)
        self.assertAlmostEqual(half['map_z_noise'], .025)
        self.assertEqual(schedule(0, 4096), dict(yaw_limit=0., cone_degrees=10., map_z_noise=0.))

    def test_same_samples_same_schedule(self):
        self.assertEqual(schedule_steps(512), 384000)
        for samples in (0, 10_000_000, 98_304_000, 196_608_000, 300_000_000):
            self.assertEqual(schedule(samples/4096, 4096), schedule(samples/512, 512))
        self.assertAlmostEqual(schedule(48000, 512)['yaw_limit'], math.pi/8)
        self.assertAlmostEqual(schedule(16000*24, 512)['yaw_limit'], math.pi)   # full at iteration 16000


class EntropyScalingTest(unittest.TestCase):
    def test_source_horizon_is_unchanged(self):
        self.assertEqual(entropy_decay(.9999, 5000), .9999)
        self.assertEqual(scaled_algorithm_cfg(PPOCfg(), 5000), PPOCfg())

    def test_end_value_matches_source(self):
        source = entropy_after(PPOCfg(), 5000)
        self.assertAlmostEqual(source, .004*.9999**5000, places=12)
        self.assertGreater(source, PPOCfg().min_ent_coef)
        cfg = scaled_algorithm_cfg(PPOCfg(), 20000)
        self.assertAlmostEqual(cfg.ent_coef_decay, .9999**.25, places=15)
        self.assertAlmostEqual(entropy_after(cfg, 20000), source, places=9)
        self.assertAlmostEqual(entropy_after(cfg, 10000), entropy_after(PPOCfg(), 2500), places=9)
        self.assertEqual(cfg.min_ent_coef, .001)
        unscaled = entropy_after(PPOCfg(), 20000)
        self.assertEqual(unscaled, .001)                # the unscaled run would sit at the floor


if __name__ == '__main__':
    unittest.main()
