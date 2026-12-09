from types import SimpleNamespace as NS
import unittest
import torch
from mdp_fixtures import synthetic_state, source_module, source_env, Selection
from source_fixtures import A
from ame2_mjlab.mdp.rewards import reward_rates, weighted_components, REWARD_SPECS
from ame2_mjlab.mdp.terminations import Stagnation, termination_flags
from ame2_mjlab.mdp.observations import goal_observation, proprioception, critic_observation
from ame2_mjlab.mdp.curriculums import schedule, TerrainLadder
from ame2_mjlab.mdp.commands import sample_patch_ids, relative_goal
from ame2_mjlab.mdp.symmetry import CriticReflection
from ame2_mjlab.mdp.events import reset_samples


class MdpTest(unittest.TestCase):
    @unittest.skipUnless(A.exists(), 'Read-only source unavailable')
    def test_all_reward_rates_against_source(self):
        s = synthetic_state()
        env = source_env(s)
        r = source_module('rewards')
        robot = Selection(body_ids=[])
        torso = Selection(body_ids=s.layout.body_ids(['torso_link']))
        foot = Selection('contact_forces', body_ids=s.feet)
        links = Selection('contact_forces', body_ids=s.bodies('^(?!d435_link|mid360_link).*_link'))
        nonfoot = Selection('contact_forces', body_ids=s.bodies('^(?!.*ankle|d435_link|mid360_link).*_link'))
        upper = Selection(joint_ids=s.joints('.*_(shoulder_(pitch|roll|yaw)|elbow)_joint'))
        scanner = Selection('height_scanner_critic')
        term = r.ame2_is_terminated_term.__new__(r.ame2_is_terminated_term)
        term._term_names = [f'early_{i}' for i in range(4)]
        expected = [
            r.ame2_position_tracking(env, command_name='base_pose', T=4., std=2.),
            r.ame2_heading_tracking(env, command_name='base_pose', T=2., dist_thr=.5),
            r.ame2_move2goal(env, 'base_pose', asset_cfg=torso),
            r.ame2_standatgoal(env, 'base_pose', foot), term(env),
            r.ame2_undesired_spinning(env, torso, yaw_rate_thr=3.),
            r.ame2_undesired_leaping(env, foot, scanner, start_time=.2),
            r.ame2_undesired_non_foot_contacts(env, nonfoot), r.ame2_undesired_stumbling(env, links),
            r.ame2_undesired_slippage(env, links, robot, slip_vel_thr=.3),
            *[r.ame2_undesired_self_collision(env, Selection('self_col_'+g, body_ids=[0])) for g in ('knee', 'torso', 'ankle')],
            r.ame2_base_roll_rate_l2(env, torso), r.ame2_joint_regularization_l2(env),
            r.ame2_action_rate_l2(env), r.ame2_link_contact_forces_l2(env, links, robot_weight=400.),
            r.ame2_body_lin_acc_l1(env, Selection(body_ids=links.body_ids), Selection('body_accel')),
            r.ame2_joint_pos_limits(env), r.ame2_joint_vel_limits(env), r.ame2_joint_torque_limits(env),
            r.ame2_optional_uppershaping(env, upper, scanner),
            r.ame2_optional_foot_yaw(env, Selection(body_ids=s.feet), torso),
        ]
        rates = reward_rates(s)
        self.assertEqual(rates.shape, (32, 23))
        for i, (name, weight) in enumerate(REWARD_SPECS):
            with self.subTest(term=name):
                torch.testing.assert_close(rates[:, i], expected[i])
        torch.testing.assert_close(weighted_components(s), rates*torch.tensor([w for _, w in REWARD_SPECS])*.02)

    @unittest.skipUnless(A.exists(), 'Read-only source unavailable')
    def test_terminations_against_source(self):
        s = synthetic_state()
        env = source_env(s); t = source_module('terminations')
        stall = Stagnation(s.root_position, s.steps)
        actual = termination_flags(s, stall)
        expected = [t.ame2_time_out(env), t.ame2_bad_orientation(env, Selection(body_ids=[0]), start_time=.2),
                    t.ame2_body_lin_acc_out_of_limit(env, 100., Selection(body_ids=s.layout.body_ids(['left_hip_pitch_link', 'right_hip_pitch_link'])),
                        Selection('body_accel'), Selection('contact_forces', body_ids=s.feet), start_time=1.),
                    t.ame2_illegal_contact(env, 400., Selection('contact_forces', body_ids=s.layout.body_ids(['torso_link', 'pelvis'])), start_time=1.),
                    t.ame2_stagnation(env, .5, 1., 5., 'base_pose')]
        torch.testing.assert_close(actual, torch.stack(expected, -1))

    @unittest.skipUnless(A.exists(), 'Read-only source unavailable')
    def test_goal_observation_and_shapes(self):
        s = synthetic_state(); env = source_env(s); o = source_module('observations')
        for cap in [None, 2.]:
            torch.manual_seed(42); expected = o.ame2_commands_obs(env, 'base_pose', cap)
            torch.manual_seed(42); actual = goal_observation(s.goal, cap)
            torch.testing.assert_close(actual, expected)
        prop = proprioception(s, corruption=False)
        critic = critic_observation(s, torch.zeros(32))
        self.assertEqual(prop.shape, (32, 100)); self.assertEqual(critic.shape, (32, 516))
        torch.testing.assert_close(prop[:, 67:96], s.prev_action.clamp(-50, 50))
        torch.testing.assert_close(critic[:, 100], 1-s.steps/800)
        torch.testing.assert_close(critic[:, 96:100], goal_observation(s.goal))

    def test_snapshot_stagnation_and_side_pairing(self):
        p = torch.zeros(2, 3); steps = torch.zeros(2, dtype=torch.long)
        stall = Stagnation(p, steps)
        self.assertFalse(stall.check(p, steps+249, torch.ones(2)*2).any())
        p[1, 2] = .6
        torch.testing.assert_close(stall.check(p, steps+250, torch.ones(2)*2), torch.tensor([True, False]))
        self.assertFalse(stall.check(p, steps+251, torch.ones(2)*2).any())
        self.assertFalse(stall.check(p, steps+1, torch.ones(2)*2).any())
        s = synthetic_state(2); s.steps[:] = 100; s.acceleration.zero_(); s.contacts.zero_()
        hips = s.layout.body_ids(['left_hip_pitch_link', 'right_hip_pitch_link'])
        s.acceleration[:, hips[0], 2] = 101.
        s.contacts[:, :, s.feet[1], 2] = 2.
        self.assertFalse(termination_flags(s, Stagnation(s.root_position, s.steps))[:, 2].any())
        s.contacts[:, :, s.feet[0], 2] = 2.
        self.assertTrue(termination_flags(s, Stagnation(s.root_position, s.steps))[:, 2].all())

    def test_schedule_and_persistent_ladder(self):
        self.assertEqual(schedule(0), dict(yaw_limit=0., cone_degrees=10., map_z_noise=0.))
        self.assertEqual(schedule(48000), schedule(96000))
        self.assertEqual(schedule(24000)['map_z_noise'], .025)
        ladder = TerrainLadder(3); levels = torch.tensor([0, 0, 9]); goal = torch.zeros(3, 4); goal[1, 0] = 5.
        for _ in range(4):
            ladder.ending_episode(torch.arange(3), goal, torch.zeros(3), levels)
        self.assertEqual(levels[0], 1); self.assertEqual(levels[1], 0)
        self.assertTrue(0 <= levels[2] < 10)
        # Promotion uses EMA and distance, without an extra time-left gate.
        ladder.success_ema[0] = .9
        ladder.ending_episode(torch.tensor([0]), goal, torch.full((3,), 16.), levels)
        self.assertEqual(levels[0], 2)
        self.assertEqual(ladder.success_ema[1], 0)

    def test_cone_and_fallback_sampling(self):
        p = torch.tensor([[[-.05, 0., 0.], [1., .1, 0.], [1., 3., 0.]]]).expand(10000, -1, -1)
        ids = sample_patch_ids(p, torch.zeros(10000, 3), 10.)
        self.assertEqual(set(ids.tolist()), {0, 1})  # No invented x>0 check.
        self.assertLess(abs((ids == 0).float().mean().item()-.5), .025)
        fallback = sample_patch_ids(p[:, 2:], torch.zeros(10000, 3), 10.)
        self.assertTrue((fallback == 0).all())
        quaternion = torch.tensor([[2**-.5, 0., 0., 2**-.5]])
        relative = relative_goal(torch.tensor([[1., 0., .2]]), torch.zeros(1), torch.zeros(1, 3), quaternion)
        torch.testing.assert_close(relative[:, :3], torch.tensor([[0., -1., .2]]), atol=1e-6, rtol=1e-6)

    def test_reflection_involution_and_field_signs(self):
        s = synthetic_state(); reflect = CriticReflection(s.layout)
        obs = torch.randn(32, s.layout.critic_dim)
        torch.testing.assert_close(reflect(reflect(obs)), obs)
        mirror = reflect(obs)
        torch.testing.assert_close(mirror[:, :9], obs[:, :9]*torch.tensor([1., -1., 1., -1., 1., -1., 1., -1., 1.]))
        for n in ['left_wrist_roll_joint', 'left_wrist_yaw_joint']:
            i = s.layout.joint_names.index(n)
            self.assertEqual(reflect.sign[i], -1.)
        self.assertEqual(reflect.sign[s.layout.joint_names.index('left_wrist_pitch_joint')], 1.)
        torch.testing.assert_close(mirror[:, 100], obs[:, 100])

    def test_reset_default_zero_wrists_and_limits(self):
        s = synthetic_state(1000)
        root = torch.zeros(1000, 13); root[:, 2] = .76; root[:, 3] = 1.
        soft = torch.tensor(s.layout.hard_limits, dtype=torch.float32)
        midpoint = soft.mean(-1); half = (soft[:, 1]-soft[:, 0])*.9/2
        soft = torch.stack((midpoint-half, midpoint+half), -1).expand(1000, -1, -1)
        actual, q, qd = reset_samples(root, torch.ones(1000, 3), s.default_q, soft, 0.)
        self.assertTrue(((actual[:, :2]-1).abs() <= .2).all())
        torch.testing.assert_close(actual[:, 2], torch.full((1000,), 1.76))
        self.assertTrue((actual[:, 7:13].abs() <= .5).all())
        self.assertTrue((q >= soft[..., 0]).all() and (q <= soft[..., 1]).all())
        wrists = [i for i, n in enumerate(s.layout.joint_names) if 'wrist' in n]
        self.assertTrue((q[:, wrists] == 0).all()); self.assertTrue((qd == 0).all())

    @unittest.skipUnless(A.exists(), 'Read-only source unavailable')
    def test_reward_order_and_weights_from_configuration(self):
        import ast
        from source_fixtures import blob
        tree = ast.parse(blob(A, '34b6fe9', 'ame2/ame2/tasks/ame2_env_cfg.py'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RewardsCfg')
        manifest = []
        for statement in cls.body:
            if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call):
                keywords = {k.arg: k.value for k in statement.value.keywords}
                if 'weight' in keywords:
                    weight = ast.literal_eval(keywords['weight'])
                    if weight:
                        manifest.append((statement.targets[0].id, weight))
        self.assertEqual(tuple(manifest), REWARD_SPECS)

    def test_startup_fields_and_subset(self):
        from ame2_mjlab.mdp.events import startup_randomization
        s = synthetic_state(3)
        b = len(s.layout.body_names)
        fields = dict(geom_friction=torch.tensor([[1., .005, .0001]]).repeat(5, 1),
                      body_mass=torch.tensor(s.layout.masses, dtype=torch.float32),
                      body_inertia=torch.ones(b, 3), body_ipos=torch.zeros(b, 3),
                      actuator_gainprm=torch.ones(29, 10), actuator_biasprm=-torch.ones(29, 10),
                      dof_armature=torch.ones(35))
        model = NS(**{k: v[None].repeat(3, *([1]*v.ndim)) for k, v in fields.items()})
        robot = NS(body_names=s.layout.body_names, indexing=NS(geom_ids=torch.arange(5),
                    body_ids=torch.arange(b), ctrl_ids=torch.arange(29), joint_v_adr=torch.arange(6, 35)))
        env = NS(scene={'robot': robot}, num_envs=3, device='cpu', sim=NS(model=model, get_default_field=fields.__getitem__))
        startup_randomization(env, torch.tensor([1]))
        for key, value in fields.items():
            torch.testing.assert_close(getattr(model, key)[0], value)
            torch.testing.assert_close(getattr(model, key)[2], value)
        torso = s.layout.body_names.index('torso_link')
        ratio = model.body_mass[1, torso]/fields['body_mass'][torso]
        torch.testing.assert_close(model.body_inertia[1, torso], fields['body_inertia'][torso]*ratio)
        self.assertTrue((model.body_ipos[1, torso].abs() <= torch.tensor([.02, .02, .04])).all())
        self.assertTrue(((model.actuator_gainprm[1, :, 0] >= .85) & (model.actuator_gainprm[1, :, 0] <= 1.15)).all())
        torch.testing.assert_close(model.actuator_gainprm[1, :, 0], -model.actuator_biasprm[1, :, 1])
        self.assertFalse(torch.allclose(model.actuator_gainprm[1, :, 0], model.dof_armature[1, 6:]))
        self.assertEqual(env.ame2_material_buckets.shape, (64, 3))

    def test_pinned_reset_lifecycle_judges_ending_goal(self):
        from mjlab.envs import ManagerBasedRlEnv
        from ame2_mjlab.mdp.curriculums import terrain_curriculum
        goal = torch.tensor([[.1, 0., 0., 0.]])
        terrain = NS(terrain_levels=torch.tensor([0]), terrain_types=torch.tensor([0]),
                     terrain_origins=torch.arange(30, dtype=torch.float32).reshape(10, 1, 3),
                     env_origins=torch.zeros(1, 3), column_names=('stones',))
        term = NS(cone_degrees=10.)
        env = NS(num_envs=1, device='cpu', scene=NS(terrain=terrain, reset=lambda ids: None),
                 sim=NS(reset=lambda ids: None), episode_length_buf=torch.tensor([800]),
                 max_episode_length=800, step_dt=.02, common_step_counter=48000*4096,  # full schedule at 1 env (resource_scaling)
                 extras={'log': {}}, _sim_step_counter=3200, cfg=NS(decimation=4),
                 _manual_reset_pending=torch.zeros(1, dtype=torch.bool))
        env.ame2_ladder = TerrainLadder(1); env.ame2_ladder.success_ema[:] = .6
        env.command_manager = NS(get_command=lambda name: goal, get_term=lambda name: term,
                                 reset=lambda ids: (goal.fill_(100), {})[1])
        env.curriculum_manager = NS(compute=lambda env_ids: terrain_curriculum(env, env_ids), reset=lambda ids: {})
        env.event_manager = NS(available_modes=(), reset=lambda ids: {})
        for name in ('observation_manager', 'action_manager', 'reward_manager', 'metrics_manager', 'termination_manager'):
            setattr(env, name, NS(reset=lambda ids: {}))
        ManagerBasedRlEnv._reset_idx(env, torch.tensor([0]))
        self.assertEqual(terrain.terrain_levels.item(), 1)
        self.assertAlmostEqual(env.ame2_ladder.success_ema.item(), .68, places=6)
        torch.testing.assert_close(env.ame2_ending_episode['goal'], torch.tensor([[.1, 0., 0., 0.]]))
        self.assertEqual(env.episode_length_buf.item(), 0)
        self.assertEqual(term.cone_degrees, 45.)
