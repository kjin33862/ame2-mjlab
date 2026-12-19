import unittest
from ame2_mjlab.tasks.g1.rl_cfg import SOURCE, LAB, LAB_ENV_COUNT_STATUS


class RunConfigTest(unittest.TestCase):
    def test_only_authorized_profile_differences(self):
        source, lab = SOURCE.to_dict(), LAB.to_dict()
        differences = {key for key in source if source[key] != lab[key]}
        self.assertEqual(differences, {'num_envs'})
        self.assertEqual((SOURCE.num_envs, SOURCE.max_iterations), (4096, 5000))
        self.assertEqual((LAB.num_envs, LAB.max_iterations), (1024, 5000))
        self.assertIn('Historical Adam', LAB_ENV_COUNT_STATUS)
        self.assertEqual(LAB.algorithm.optimizer, 'Muon')
        self.assertEqual(LAB.algorithm.precision, 'fp32')
        self.assertEqual((LAB.num_steps_per_env, LAB.save_interval, SOURCE.save_interval), (24, 2000, 2000))
