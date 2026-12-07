import contextlib
import io
import unittest
from types import SimpleNamespace as NS
import mujoco
import torch
import warp as wp
wp.config.kernel_cache_dir = '/tmp/ame2-warp'
from ame2_mjlab.tasks.g1.env_cfg import make_env_cfg
from ame2_mjlab.tasks.g1.environment import Ame2Env
from ame2_mjlab.mdp.rewards import REWARD_NAMES
from ame2_mjlab.sensors.contacts import SourceContactSensor


class RegistryTest(unittest.TestCase):
    def test_registered_configs_and_source_play(self):
        from mjlab.tasks.registry import list_tasks, load_env_cfg, load_runner_cls
        from ame2_mjlab.learning.runner import TeacherRunner
        self.assertIn('Ame2-G1', list_tasks()); self.assertIn('Ame2-G1-Lab', list_tasks())
        for task, n in [('Ame2-G1', 4096), ('Ame2-G1-Lab', 1024)]:
            cfg = load_env_cfg(task)
            self.assertEqual(cfg.scene.num_envs, n)
            self.assertEqual((cfg.scene.terrain.source_cfg.num_rows, cfg.scene.terrain.source_cfg.num_cols), (10, 60))
            self.assertEqual(tuple(cfg.rewards), REWARD_NAMES)
            self.assertIs(load_runner_cls(task), TeacherRunner)
            self.assertEqual((cfg.sim.mujoco.timestep, cfg.decimation, cfg.episode_length_s), (.005, 4, 16.))
        play = load_env_cfg('Ame2-G1', play=True)
        self.assertEqual(play.scene.num_envs, 50)
        self.assertEqual(play.actions['joint_pos'].delay_range, (0, 0))
        self.assertFalse(play.ame2_corruption or play.ame2_schedules)
        self.assertNotIn('startup', play.events)
        self.assertEqual(play.scene.terrain.source_cfg.difficulty_range, (.93, .93))
        self.assertEqual(tuple(play.scene.terrain.source_cfg.sub_terrains), ('stones',))

    def test_force_based_air_time(self):
        state = NS(**{key: torch.zeros(1, 1) for key in ('current_air_time', 'last_air_time', 'current_contact_time', 'last_contact_time')},
                   last_time=torch.zeros(1))
        data = NS(found=torch.ones(1, 1), force=torch.zeros(1, 1, 3))
        sensor = NS(_air_time_state=state, _data=NS(time=torch.tensor([.005])),
                    cfg=NS(fields=('found', 'force'), num_slots=1), _extract_sensor_data=lambda: data)
        SourceContactSensor._update_air_time_tracking(sensor)
        self.assertEqual(state.current_contact_time.item(), 0.)
        self.assertAlmostEqual(state.current_air_time.item(), .005)
        data.force[:, :, 2] = 2.; sensor._data.time[:] = .01
        SourceContactSensor._update_air_time_tracking(sensor)
        self.assertAlmostEqual(state.current_contact_time.item(), .005)
        self.assertAlmostEqual(state.last_air_time.item(), .01)


class EnvironmentSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = make_env_cfg('lab', smoke_fixture='climb_up')
        cfg.scene.num_envs = 1
        # Keep the full original profile intact; this is an explicit fixture.
        with contextlib.redirect_stdout(io.StringIO()):
            cls.env = Ame2Env(cfg, device='cpu')

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_reset_step_shapes_reward_components_and_clean_critic(self):
        env = self.env
        obs, _ = env.reset()
        self.assertEqual({k: tuple(v.shape) for k, v in obs.items()},
            dict(teacher_prop=(1, 100), teacher_mapping=(1, 26, 15, 3), critic=(1, 516)))
        for _ in range(3):
            obs, reward, terminated, timeout, extras = env.step(torch.zeros(1, 29))
            self.assertEqual(tuple(extras['reward_names']), REWARD_NAMES)
            torch.testing.assert_close(reward, extras['reward_components'].sum(-1))
            self.assertTrue(all(torch.isfinite(v).all() for v in obs.values()))
        a = env.observation_manager.compute(update_history=True); b = env.observation_manager.compute(update_history=True)
        torch.testing.assert_close(a['critic'], b['critic'], atol=0, rtol=0)
        self.assertFalse(torch.equal(a['teacher_prop'], b['teacher_prop']))

    def test_timeout_capture_before_reset(self):
        env = self.env; env.reset()
        old_goal = env.command_manager.get_command('base_pose').clone()
        env.episode_length_buf[:] = 799
        obs, reward, terminated, timeout, extras = env.step(torch.zeros(1, 29))
        self.assertTrue(timeout.item())
        self.assertEqual(env.episode_length_buf.item(), 0)
        torch.testing.assert_close(env.ame2_ending_episode['goal'], old_goal)
        self.assertEqual(env.ame2_ending_episode['time_left'].item(), 0.)
        self.assertEqual(extras['reward_components'][0, 4].item(), 0.)
        torch.testing.assert_close(reward, extras['reward_components'].sum(-1))
        captured = extras['reward_components'].clone()
        env.reward_manager._step_reward.zero_()
        torch.testing.assert_close(extras['reward_components'], captured)

    def test_actual_contact_and_applied_torque_mapping(self):
        env = self.env; env.reset()
        robot = env.scene['robot']
        root = robot.data.default_root_state.clone()
        root[:, :3] += env.scene.env_origins
        root[:, 2] -= .10  # Controlled contact fixture, no training/reset change.
        robot.write_root_link_pose_to_sim(root[:, :7])
        robot.write_root_com_velocity_to_sim(torch.zeros(1, 6))
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros(1, 29))
        env.sim.forward()
        env.step(torch.zeros(1, 29))
        state = env.ame2_state()
        self.assertGreater(state.contacts.norm(dim=-1).amax().item(), 1.)
        limits = torch.tensor(env.ame2_layout.effort_limits)
        self.assertTrue((state.torque.abs() <= limits+1e-3).all())


class HeightfieldEnvironmentSmokeTest(unittest.TestCase):
    def test_source_heightfield_as_native_hfield_reset_and_step(self):
        cfg = make_env_cfg('lab', smoke_fixture='rough'); cfg.scene.num_envs = 1
        with contextlib.redirect_stdout(io.StringIO()):
            env = Ame2Env(cfg, device='cpu')
            try:
                obs, _ = env.reset()
                # Native terrain: the open source heightfield becomes an hfield (no flexes).
                m = env.sim.mj_model
                self.assertEqual(m.nflex, 0)
                self.assertGreater(m.nhfield, 0)
                terrain = m.geom_bodyid == m.body('terrain').id
                self.assertTrue((m.geom_type[terrain] == mujoco.mjtGeom.mjGEOM_HFIELD).any())
                self.assertEqual(env.sim.mj_model.nv, 35)  # No terrain DoFs.
                for _ in range(2):
                    obs, reward, _, _, extras = env.step(torch.zeros(1, 29))
                    torch.testing.assert_close(extras['reward_components'].sum(-1), reward)
                    self.assertTrue(all(torch.isfinite(v).all() for v in obs.values()))
            finally:
                env.close()
