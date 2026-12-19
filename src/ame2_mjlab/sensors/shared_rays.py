"""Height-scan rays against ONE static terrain BVH shared by all envs.

mjlab's RayCastSensor casts through a MuJoCo-Warp render context with one BVH per world:
it copies every geom's size and pose for each of the 1024 worlds (with exact stone geoms,
about 5.5 GB). Isaac Lab's RayCaster in the source casts against a single static terrain
mesh for all envs instead. This does the same with MuJoCo-Warp's own kernel: a render
context for a single world holds the BVH of the static terrain (the scan's geom groups;
static geoms only, checked), and all envs' rays are cast as one batch in that world.

The ray kernel, the per-geom intersection code, the geom-group filter and the per-ray body
exclusion are the backend's, unchanged; only the BVH is shared. Ray origins and directions
(grid, yaw alignment, drift) are prepared by the sensor as before, and its postprocessing
(misses, hit positions) is unchanged. scripts/tools/check_shared_scan.py compares both paths.
"""
import mujoco
import numpy as np
import warp as wp


class SharedTerrainRays:
    def __init__(self, mj_model, wp_model, device, geom_groups):
        import mujoco_warp as mjwarp
        groups = sorted(geom_groups)
        enabled = np.isin(mj_model.geom_group, groups)
        weld = mj_model.body_weldid[mj_model.geom_bodyid]
        if (weld[enabled] != 0).any():
            names = [mj_model.geom(g).name for g in np.flatnonzero(enabled & (weld != 0))[:5]]
            raise ValueError(f'shared terrain BVH: geom groups {groups} contain moving geoms {names}')
        self.model = wp_model
        self.device = device
        mjd = mujoco.MjData(mj_model)
        mujoco.mj_forward(mj_model, mjd)
        with wp.ScopedDevice(device):
            # one world: static geom poses are identical in every world
            self.data = mjwarp.put_data(mj_model, mjd, nworld=1, nconmax=max(mjd.ncon, 1), njmax=max(mjd.nefc, 1))
            self.rc = mjwarp.create_render_context(
                mjm=mj_model, nworld=1, cam_res=None, render_rgb=None, render_depth=None,
                use_textures=False, use_shadows=False, enabled_geom_groups=groups,
                cam_active=[False]*mj_model.ncam, render_seg=None)
        self._exclude = {}

    def cast(self, sensor):
        """Cast a RayCastSensor's prepared rays (all envs) into its output arrays."""
        from mujoco_warp import rays
        B, N = sensor._ray_pnt.shape
        key = id(sensor)
        if key not in self._exclude:
            per_ray = sensor._ray_bodyexclude.numpy()
            self._exclude[key] = wp.array(np.tile(per_ray, B), dtype=int, device=self.device)
        flat = lambda a: a.reshape((1, B*N))
        with wp.ScopedDevice(self.device):
            rays(m=self.model, d=self.data, pnt=flat(sensor._ray_pnt), vec=flat(sensor._ray_vec),
                 geomgroup=sensor._geomgroup, flg_static=True, bodyexclude=self._exclude[key],
                 dist=flat(sensor._ray_dist), geomid=flat(sensor._ray_geomid),
                 normal=flat(sensor._ray_normal), rc=self.rc)
