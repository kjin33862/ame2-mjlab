# Adapted from mjlab manager_based_rl_env.py (Apache-2.0); see NOTICE.
from __future__ import annotations
import mjlab.envs.manager_based_rl_env as base
import torch
from prettytable import PrettyTable
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sim.sim import Simulation
from mjlab.utils.logging import print_info
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from ame2_mjlab.terrains.entity import SourceScene
from ame2_mjlab.tasks.g1.robot import nominal_layout
from ame2_mjlab.mdp.state import State
from ame2_mjlab.mdp.rewards import reward_rates, REWARD_NAMES
from ame2_mjlab.mdp.terminations import Stagnation, termination_flags
from ame2_mjlab.sensors.contacts import source_history, pair_history_sum


class Ame2Env(base.ManagerBasedRlEnv):
    def __init__(self, cfg: ManagerBasedRlEnvCfg, device: str, render_mode: str | None=None, **kwargs) -> None:
        self._ame2_phase = 'observations'
        self._ame2_state_cache = None
        self._ame2_flags_cache = None
        self._ame2_rates_cache = None
        self._ame2_stagnation = None
        self._ame2_in_step = False
        self._ame2_step_components = None
        self.ame2_probe = None          # optional diagnostics callable (logging only), run before resets
        self._ame2_probe_out = None
        self.ame2_schedule = dict(yaw_limit=3.14 / 4, cone_degrees=45.0, map_z_noise=0.05)
        self.ame2_layout = nominal_layout()
        self.cfg = cfg
        if self.cfg.seed is not None:
            self.cfg.seed = self.seed(self.cfg.seed)
        self._sim_step_counter = 0
        self.extras = {}
        self.obs_buf = {}
        self._manual_reset_pending = torch.zeros(self.cfg.scene.num_envs, dtype=torch.bool, device=device)
        self.scene = SourceScene(self.cfg.scene, device=device)
        # Physics correctness fix: raise the backend's per geom-hfield contact cap before any
        # collision kernel is built (see ame2_mjlab.hfield_contacts and docs/parity.md).
        if self.cfg.ame2_hfield_max_contacts:
            from ame2_mjlab.hfield_contacts import apply_hfield_contact_cap
            apply_hfield_contact_cap(self.cfg.ame2_hfield_max_contacts)
        if self.cfg.ame2_static_pairs:
            from ame2_mjlab import static_pairs
            static_pairs.install()
        self.sim = Simulation(num_envs=self.scene.num_envs, cfg=self.cfg.sim, spec=self.scene.spec, variant_info=self.scene.collect_variant_info(), device=device)
        # Simulator setting (no change to contacts): the board's ~9k static terrain geoms push the
        # backend's automatic choice to SAP_SEGMENTED, which sorts every geom in every world each
        # substep. NXN tests only the precomputed robot-terrain/self pairs; the AABB filter is a
        # conservative bound test like the default OBB one. Equivalence is checked in
        # scripts/tools/check_native_board.py; see docs/parity.md.
        if self.cfg.ame2_broadphase is not None:
            from mujoco_warp._src.types import BroadphaseType, BroadphaseFilter
            opt = self.sim.wp_model.opt
            opt.broadphase = BroadphaseType[self.cfg.ame2_broadphase]
            opt.broadphase_filter = BroadphaseFilter(0)
            for name in self.cfg.ame2_broadphase_filter:
                opt.broadphase_filter |= BroadphaseFilter[name]
            self.sim.create_graph()
        # The pinned G1 has no passive joint/tendon springs. Static triangle
        # surfaces have no elastic dynamics either. Skipping the zero spring
        # contribution avoids the backend's static-flex elasticity array bug.
        native_names = {self.sim.mj_model.sensor(i).name.split('/')[-1] for i in range(self.sim.mj_model.nsensor)}
        inactive_diagnostics = {'imu_ang_vel', 'imu_lin_vel', 'imu_lin_acc', 'imu_upvector', 'root_angmom'}
        if not native_names.issubset(inactive_diagnostics):
            raise ValueError('Unexpected native sensors: teacher observations require direct state/force adapters')
        if self.sim.mj_model.jnt_stiffness.any() or self.sim.mj_model.ntendon:
            raise ValueError('The teacher adapter requires the pinned spring-free G1 model')
        if self.sim.mj_model.nflex and not self.sim.mj_model.flex_rigid.all():
            raise ValueError('Terrain triangle surfaces must be rigid/static')
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self._ame2_shared_scan()
        if self.scene.sensor_context is not None:
            self.sim.set_sensor_context(self.scene.sensor_context)
        print_info('')
        table = PrettyTable()
        table.title = 'Base Environment'
        table.field_names = ['Property', 'Value']
        table.align['Property'] = 'l'
        table.align['Value'] = 'l'
        table.add_row(['Number of environments', self.num_envs])
        table.add_row(['Environment device', self.device])
        table.add_row(['Environment seed', self.cfg.seed])
        table.add_row(['Physics step-size', self.physics_dt])
        table.add_row(['Environment step-size', self.step_dt])
        print_info(table.get_string())
        print_info('')
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(cfg.scene.num_envs, device=device, dtype=torch.long)
        self.render_mode = render_mode
        self._offline_renderer: OffscreenRenderer | None = None
        if self.render_mode == 'rgb_array':
            renderer = OffscreenRenderer(model=self.sim.mj_model, cfg=self.cfg.viewer, scene=self.scene, sim_model=self.sim.model, expanded_fields=self.sim.expanded_fields)
            renderer.initialize()
            self._offline_renderer = renderer
        self.metadata['render_fps'] = 1.0 / self.step_dt
        self.load_managers()
        self.setup_manager_visualizers()

    def ame2_begin_observations(self):
        if self._ame2_phase != 'observations':
            self._ame2_state_cache = None
            self._ame2_phase = 'observations'

    def ame2_state(self):
        if self._ame2_state_cache is not None:
            return self._ame2_state_cache
        if self._ame2_phase == 'ending':
            # Source critic rays are lazy/current at reward time. Refresh rays
            # against the same one-substep-old kinematics seen by M managers.
            self.sim.sense()
        if self.sim.data.nacon.item() > self.sim.wp_data.naconmax:
            raise RuntimeError('Contact capacity exceeded; source contacts must not be silently truncated')
        if (self.sim.data.nefc > self.sim.wp_data.njmax).any():
            raise RuntimeError('Constraint capacity exceeded; measure capacities before training')
        robot = self.scene['robot']; d = robot.data
        sensor = self.scene['contacts']
        names = tuple(n.split('/')[-1] for n in sensor.primary_names)
        contact_ids = [names.index(n) for n in self.ame2_layout.body_names]
        scan = self.scene['height_scanner_critic'].data
        raw_height = torch.where(scan.distances >= 0, scan.hit_pos_w[..., 2], float('inf'))
        pairs = {group: pair_history_sum([self.scene[c.name] for c in cfgs])
                 for group, cfgs in self.cfg.ame2_pair_cfgs.items()}
        state = State(self.ame2_layout, d.root_link_pos_w, d.root_link_quat_w,
            d.root_com_lin_vel_b, d.root_com_ang_vel_b, d.body_com_lin_vel_w,
            d.body_com_ang_vel_w, d.body_link_quat_w, d.projected_gravity_b,
            d.joint_pos, d.joint_vel, d.joint_acc,
            d.data.qfrc_actuator[:, d.indexing.joint_v_adr], d.default_joint_pos, d.default_joint_vel,
            self.action_manager.action, self.action_manager.prev_action,
            self.command_manager.get_command('base_pose'), self.episode_length_buf,
            source_history(sensor, self.ame2_layout.body_names), sensor.data.current_contact_time[:, contact_ids],
            sensor.compute_first_contact(self.step_dt)[:, contact_ids], self.scene['body_accel'].data.acc_w,
            raw_height, pairs, torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device),
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
        self._ame2_state_cache = state
        return state

    def ame2_termination_flags(self):
        if self._ame2_flags_cache is None:
            state = self.ame2_state()
            if self._ame2_stagnation is None:
                self._ame2_stagnation = Stagnation(state.root_position, state.steps)
            flags = termination_flags(state, self._ame2_stagnation)
            state.early_terms = flags[:, 1:]
            state.time_out = flags[:, 0]
            self._ame2_flags_cache = flags
        return self._ame2_flags_cache

    def ame2_reward_rates(self):
        if self._ame2_rates_cache is None:
            self._ame2_rates_cache = reward_rates(self.ame2_state())
            if not torch.isfinite(self._ame2_rates_cache).all():
                raise FloatingPointError('Non-finite reward rate before manager sanitization')
        return self._ame2_rates_cache

    def _reset_idx(self, env_ids=None):
        if self._ame2_in_step:
            # Capture all envs before reset hooks can reuse manager buffers.
            self._ame2_step_components = self.reward_manager._step_reward.clone()*self.step_dt
            if self.ame2_probe is not None and self._ame2_probe_out is None:
                self._ame2_probe_out = self.ame2_probe()
        super()._reset_idx(env_ids)
        if not self._ame2_in_step:
            self._ame2_state_cache = None

    def _ame2_shared_scan(self):
        """Height scanners on the shared static terrain BVH: cast in the sim's sense step,
        at the same point as the backend's sensor context (sensors/shared_rays.py)."""
        from ame2_mjlab.sensors.height_scan import HeightScanSensor
        scans = [s for s in self.scene.sensors.values()
                 if isinstance(s, HeightScanSensor) and not s.requires_sensor_context]
        self._ame2_scans = scans
        if not scans:
            return
        from ame2_mjlab.sensors.shared_rays import SharedTerrainRays
        groups = {g for s in scans for g in s.cfg.include_geom_groups}
        self._ame2_rays = SharedTerrainRays(self.sim.mj_model, self.sim.wp_model, self.sim.wp_device, groups)
        backend_sense = self.sim.sense

        def sense():
            backend_sense()
            for s in scans:
                s.prepare_rays()
                self._ame2_rays.cast(s)
                s.postprocess_rays()
        self.sim.sense = sense

    def step(self, action):
        self._ame2_phase = 'ending'
        self._ame2_state_cache = self._ame2_flags_cache = self._ame2_rates_cache = None
        self._ame2_step_components = None
        self._ame2_probe_out = None
        self._ame2_in_step = True
        try:
            result = super().step(action.clamp(-100., 100.))
        finally:
            self._ame2_in_step = False
        obs, reward, terminated, truncated, extras = result
        components = self._ame2_step_components
        if components is None:
            components = self.reward_manager._step_reward.clone()*self.step_dt
        torch.testing.assert_close(components.sum(-1), reward, atol=1e-5, rtol=1e-5)
        extras['reward_components'] = components
        extras['reward_names'] = REWARD_NAMES
        extras['time_outs'] = truncated.clone()
        if self.ame2_probe is not None:
            extras['ame2_probe'] = self._ame2_probe_out if self._ame2_probe_out is not None else self.ame2_probe()
        return obs, reward, terminated, truncated, extras
