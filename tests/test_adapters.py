import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from ame2_mjlab.tasks.g1.robot import nominal_layout
from ame2_mjlab.mdp.actions import SubstepDelay
from ame2_mjlab.sensors.acceleration import FiniteDifferences
from ame2_mjlab.sensors.contacts import source_history, pair_collision, self_contact_cfgs, all_link_contact_cfg
from ame2_mjlab.sensors.height_scan import SourceGridPattern, grid_coordinates, scan_heights, mapping_from_sensor


class AdapterTest(unittest.TestCase):
    def test_robot(self):
        layout = nominal_layout()
        m = json.loads(Path('docs/robot_manifest.json').read_text())
        self.assertEqual(layout.joint_names, tuple(j['name'] for j in m['joints']))
        self.assertEqual(layout.contact_names, tuple(m['critic_contact_bodies']))
        self.assertEqual(layout.critic_dim, 516)
        self.assertAlmostEqual(layout.default_root_height, .76)
        np.testing.assert_allclose(layout.action_scale, [j['action_scale'] for j in m['joints']])
        for n, v in zip(layout.joint_names, layout.velocity_limits):
            self.assertGreater(v, 0)
            if 'ankle' in n or n in ('waist_roll_joint', 'waist_pitch_joint'):
                self.assertEqual(v, 37)

    def test_substep_delay_and_reset_subset(self):
        old = torch.tensor([[1.], [2.]])
        delay = SubstepDelay(old)
        delay.steps[:] = torch.tensor([0, 1])
        new = old+10
        torch.testing.assert_close(delay.apply(new), torch.tensor([[11.], [2.]]))
        # Five ms later, within the same policy step, both have the new target.
        torch.testing.assert_close(delay.apply(new), new)
        delay.reset(old, torch.tensor([1]))
        torch.testing.assert_close(delay.history[0], new[0].expand(2, -1))
        torch.testing.assert_close(delay.history[1], old[1].expand(2, -1))
        many = SubstepDelay(torch.zeros(1000, 29))
        many.reset(torch.zeros(1000, 29))
        self.assertEqual(set(many.steps.tolist()), {0, 1})

    def test_force_mapping_and_no_pair_cancellation(self):
        def sensor(sign):
            f = torch.zeros(2, 1, 4, 3)
            f[:, :, 2, 0] = sign*2
            return SimpleNamespace(data=SimpleNamespace(force_history=f), primary_names=('robot/torso_link',))
        a, b = sensor(1), sensor(-1)
        self.assertEqual(source_history(a, ('torso_link',)).shape, (2, 4, 1, 3))
        torch.testing.assert_close(pair_collision([a, b]), torch.ones(2))
        groups = self_contact_cfgs()
        self.assertEqual(len(groups['torso']), 8)
        self.assertTrue(all(c.secondary_policy == 'error' for values in groups.values() for c in values))
        self.assertEqual(all_link_contact_cfg().history_length, 4)

    def test_lazy_acceleration_reset_and_elapsed_time(self):
        p = torch.zeros(2, 1, 3)
        fd = FiniteDifferences(p, p)
        fd.reset(p, p, torch.tensor([0]))
        for _ in range(4): fd.update(.005)
        result = fd.read(p+.02)
        torch.testing.assert_close(result.acc_w[0], torch.zeros(1, 3))
        torch.testing.assert_close(result.acc_w[1], torch.full((1, 3), 50.))
        fd.update(.02)
        fd.read(p+.08)
        self.assertEqual(fd.blank[0], 0)
        fd.update(.02)
        result = fd.read(p+.18)
        torch.testing.assert_close(result.acc_w, torch.full_like(p, 100.))
        previous = result.acc_w.clone()
        torch.testing.assert_close(fd.read(p+100).acc_w, previous)

    def test_grid_and_height_reference(self):
        rays, directions = SourceGridPattern().generate_rays(None, 'cpu')
        grid = grid_coordinates()
        self.assertEqual(grid.shape, (26, 15, 2))
        torch.testing.assert_close(rays[:, :2], grid.reshape(390, 2))
        torch.testing.assert_close(grid[0, 0], torch.tensor([-.5, -.56]))
        torch.testing.assert_close(grid[-1, -1], torch.tensor([1.5, .56]))
        self.assertTrue((rays[:, 2] == 20).all())
        # A tilted test surface labels rays by xy; catch swaps/transposes.
        z = .1*rays[:, 0]+.2*rays[:, 1]
        sensor = SimpleNamespace(data=SimpleNamespace(hit_pos_w=torch.stack((rays[:, 0], rays[:, 1], z), -1)[None],
            pos_w=torch.tensor([[0., 0., .76]]), distances=torch.ones(1, 390)))
        mapping = mapping_from_sensor(sensor, noise=None)
        torch.testing.assert_close(mapping[0, :, :, 2], .1*grid[..., 0]+.2*grid[..., 1]-.02)
        out = scan_heights(torch.tensor([[1., float('inf')], [float('nan'), float('inf')]]), torch.ones(2),
                           bias_range=(-1., -1.), clip=False)
        torch.testing.assert_close(out, torch.tensor([[.74, -.26], [-11., -11.]]))

    def test_raw_clip_precedes_robot_transform(self):
        from ame2_mjlab.mdp.actions import DelayedJointPositionAction
        layout = nominal_layout()
        term = DelayedJointPositionAction.__new__(DelayedJointPositionAction)
        term._raw_actions = torch.zeros(1, 29)
        term._scale = torch.tensor(layout.action_scale, dtype=torch.float32)
        term._offset = torch.tensor(layout.default_joint_pos, dtype=torch.float32)
        term.cfg = SimpleNamespace(clip=None)
        raw = torch.linspace(-200, 200, 29)[None]
        term.process_actions(raw)
        torch.testing.assert_close(term._processed_actions, raw.clamp(-100, 100)*term._scale+term._offset)
        torch.testing.assert_close(term._raw_actions, raw.clamp(-100, 100))

    def test_mjlab_ray_preparation_with_world_drift(self):
        import warp as wp
        wp.config.kernel_cache_dir = '/tmp/ame2-warp'
        from mjlab.sensor.builtin_sensor import ObjRef
        from ame2_mjlab.sensors.height_scan import HeightScanSensor, HeightScanSensorCfg
        sensor = HeightScanSensor(HeightScanSensorCfg(name='scan', frame=ObjRef('body', 'pelvis', 'robot')))
        position = torch.tensor([[[1., 2., .76]], [[3., 4., .76]]])
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).expand(2, 1, 3, 3)
        sensor._data = SimpleNamespace(xpos=position, xmat=rotation)
        sensor._model = SimpleNamespace()
        sensor._frame_infos = [('body', 0, 0)]
        sensor._num_rays_per_frame = 390
        sensor._num_rays = 390
        sensor._local_offsets, sensor._local_directions = SourceGridPattern().generate_rays(None, 'cpu')
        sensor._ray_pnt = wp.zeros((2, 390), dtype=wp.vec3, device='cpu')
        sensor._ray_vec = wp.zeros((2, 390), dtype=wp.vec3, device='cpu')
        sensor.drift = torch.tensor([[.01, -.02, .03], [-.02, .01, -.04]])
        sensor.prepare_rays()
        expected = position+sensor.drift[:, None]+sensor._local_offsets[None] @ rotation[0, 0].T
        torch.testing.assert_close(wp.to_torch(sensor._ray_pnt), expected)
        torch.testing.assert_close(sensor._cached_frame_pos, position+sensor.drift[:, None])
        torch.testing.assert_close(sensor._cached_frame_pos[:, 0, 2], torch.tensor([.79, .72]))
        # Repeating preparation must not accumulate drift into underlying poses.
        sensor.prepare_rays()
        torch.testing.assert_close(wp.to_torch(sensor._ray_pnt), expected)
        original = sensor.drift[0].clone()
        sensor.reset(torch.tensor([1]))
        torch.testing.assert_close(sensor.drift[0], original)
        self.assertTrue((sensor.drift[1].abs() <= .04).all())
