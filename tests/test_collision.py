from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
import mujoco
import numpy as np
import trimesh
import warp as wp
wp.config.kernel_cache_dir = '/tmp/ame2-warp'
from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1 as CFG
from ame2_mjlab.terrains.allocation import generate_tile
from ame2_mjlab.terrains.collision import collision_pieces, add_mesh_geom, import_tile
from ame2_mjlab.terrains.flat_patches import MeshRaycaster
from ame2_mjlab.terrains.height_field import convert_height_field_to_mesh


def probe_model(meshes):
    spec = mujoco.MjSpec(); body = spec.worldbody.add_body(name='terrain')
    for i, mesh in enumerate(meshes):
        add_mesh_geom(spec, body, mesh, f'piece_{i}', ray_visible=False)
    probe = spec.worldbody.add_body(name='probe'); probe.add_freejoint()
    probe.add_geom(name='probe_geom', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(.0001, 0, 0), mass=1.)
    model = spec.compile()
    return model, mujoco.MjData(model)


class CollisionTest(unittest.TestCase):
    def test_nonconvex_source_top_decomposition_and_native_contacts(self):
        tile = generate_tile(CFG, 'climb_up', .55, 713, row=5, column=30, sample_patches=False)
        tested = 0
        for mesh in tile.meshes:
            if mesh.is_convex: continue
            pieces = list(collision_pieces(mesh))
            self.assertTrue(all(p.is_convex for p in pieces))
            self.assertAlmostEqual(sum(p.volume for p in pieces), mesh.volume, places=6)
            ray = MeshRaycaster(mesh)
            rng = np.random.default_rng(1)
            xy = rng.uniform(mesh.bounds[0, :2], mesh.bounds[1, :2], (40, 2))
            h = ray.heights(xy)
            valid = np.isfinite(h); xy, h = xy[valid], h[valid]
            actual = MeshRaycaster(trimesh.util.concatenate(pieces)).heights(xy)
            np.testing.assert_allclose(actual, h, atol=8*np.spacing(np.float32(100.)))
            # Native geomDistance uses each collider's convex geometry, not the
            # original display mesh: catches a ray-only parity false positive.
            model, data = probe_model(pieces)
            probe = model.geom('probe_geom').id
            for point, z in zip(xy[:8], h[:8]):
                data.qpos[:3] = [*point, z]
                data.qpos[3:7] = [1, 0, 0, 0]
                mujoco.mj_forward(model, data)
                distance = min(mujoco.mj_geomDistance(model, data, probe, i, 2., None) for i in range(probe))
                self.assertAlmostEqual(distance, -.0001, delta=3e-5)
            tested += 1
        self.assertGreater(tested, 0)

    def test_gap_is_not_filled_by_field_hull(self):
        cfg = deepcopy(CFG); cfg.sub_terrains['gap'].floor_ratio = 0.
        tile = generate_tile(cfg, 'gap', 1., 53, row=5, column=30, sample_patches=False)
        pieces = [p for mesh in tile.meshes for p in collision_pieces(mesh)]
        ray = MeshRaycaster(trimesh.util.concatenate(tile.meshes))
        xy = np.array([[tile.origin[0]+1.+cfg.sub_terrains['gap'].max_gap/2, tile.origin[1]]])
        self.assertTrue(np.isinf(ray.heights(xy)).all())
        model, data = probe_model(pieces)
        data.qpos[:3] = [*xy[0], tile.origin[2]]; data.qpos[3] = 1.
        mujoco.mj_forward(model, data)
        probe = model.geom('probe_geom').id
        self.assertGreater(min(mujoco.mj_geomDistance(model, data, probe, i, 2., None) for i in range(probe)), .05)

    def test_quantized_steep_heightfield_static_triangles(self):
        for heights in [np.zeros((3, 3), dtype=np.int16), np.array([[0, 0, 0], [0, 100, 100], [0, 100, 100]], dtype=np.int16)]:
            v, f = convert_height_field_to_mesh(heights, .1, .005, .75)
            original = trimesh.Trimesh(vertices=v, faces=f)
            spec = mujoco.MjSpec(); body = spec.worldbody.add_body(name='terrain')
            import_tile(spec, body, NS(row=0, column=0, meshes=[original]))
            probe = spec.worldbody.add_body(name='probe'); probe.add_freejoint()
            probe.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(.0001, 0, 0), mass=1.)
            model = spec.compile(); data = mujoco.MjData(model)
            self.assertEqual(model.nflex, 1)
            self.assertTrue(model.flex_rigid[0])
            self.assertEqual(model.flex_radius[0], 0.)
            np.testing.assert_allclose(model.flex_vert, original.vertices)
            expected_faces = original.faces[original.area_faces > 1e-14]
            np.testing.assert_array_equal(model.flex_elem.reshape(-1, 3), expected_faces)
            # An open source surface must not acquire a solid base underneath.
            data.qpos[:3] = [.073, .029, -.5]; data.qpos[3] = 1.
            mujoco.mj_forward(model, data)
            self.assertEqual(data.ncon, 0)
            for face, normal, area in zip(original.triangles, original.face_normals, original.area_faces):
                if area <= 1e-14: continue
                data.qpos[:3] = face.mean(0); data.qpos[3] = 1.
                mujoco.mj_forward(model, data)
                self.assertGreater(data.ncon, 0)  # Includes source vertical faces.

    def test_triangle_backend_force_decoder(self):
        from mjlab.sim.sim import Simulation, SimulationCfg, MujocoCfg
        from ame2_mjlab.sensors.contact_bank import ContactBank
        spec = mujoco.MjSpec(); spec.worldbody.add_body(name='terrain')
        spec.add_flex(name='surface', dim=2, radius=0., vert=[0., 0., 0., 1., 0., 0., 0., 1., 0.],
                      vertbody=['terrain']*3, elem=[0, 1, 2], contype=1, conaffinity=1, condim=3)
        body = spec.worldbody.add_body(name='robot/sphere', pos=(.2, .2, .009))
        body.add_freejoint(); body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(.01, 0, 0), mass=1.)
        model = spec.compile()
        sim = Simulation(1, SimulationCfg(nconmax=32, njmax=64, mujoco=MujocoCfg(disableflags=('sensor', 'spring'))), model=model, device='cpu')
        bank = ContactBank(NS(body_names=('sphere',)))
        bank.initialize(model, sim.model, sim.data, 'cpu')
        sim.forward(); bank.refresh()
        force = wp.to_torch(bank.forces)
        self.assertTrue(np.isfinite(force.numpy()).all())
        self.assertGreater(force[0, 0, 2].item(), 0.)  # Physical force on sphere points up.
        self.assertGreater(wp.to_torch(bank.counts)[0, 0].item(), 0)

        # Check direction and units against native CPU MuJoCo's contact force.
        native = mujoco.MjData(sim.mj_model)
        mujoco.mj_forward(sim.mj_model, native)
        expected = np.zeros(3)
        for i in range(native.ncon):
            wrench = np.zeros(6)
            mujoco.mj_contactForce(sim.mj_model, native, i, wrench)
            contact = native.contact[i]
            vector = contact.frame.reshape(3, 3).T @ wrench[:3]
            if contact.geom[0] == 0: expected -= vector
            if contact.geom[1] == 0: expected += vector
        np.testing.assert_allclose(force[0, 0].numpy(), expected, rtol=2e-3, atol=1e-3)
