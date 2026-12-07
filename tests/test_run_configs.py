import unittest
from ame2_mjlab.tasks.g1.rl_cfg import SOURCE, LAB, LAB_ENV_COUNT_STATUS


class RunConfigTest(unittest.TestCase):
    def test_only_authorized_profile_differences(self):
        source, lab = SOURCE.to_dict(), LAB.to_dict()
        differences = {key for key in source if source[key] != lab[key]}
        self.assertEqual(differences, {'num_envs', 'max_iterations', 'save_interval'})
        self.assertEqual((SOURCE.num_envs, SOURCE.max_iterations), (4096, 5000))
        self.assertEqual((LAB.num_envs, LAB.max_iterations), (1024, 10000))
        self.assertIn('MEASURED', LAB_ENV_COUNT_STATUS)
        self.assertEqual(LAB.algorithm.optimizer, 'Adam')
        self.assertEqual(LAB.algorithm.precision, 'fp32')
        self.assertEqual((LAB.num_steps_per_env, LAB.save_interval, SOURCE.save_interval), (24, 500, 2000))
