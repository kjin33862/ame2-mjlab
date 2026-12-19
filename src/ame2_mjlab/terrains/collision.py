"""Convex collision pieces preserving source triangle surfaces and holes.

Closed nonconvex pieces are tetrahedralized only after proving an interior
kernel point exists. Open heightfield triangles use static zero-thickness
triangle flex surfaces, preserving quantized tops and vertical step faces. Rendering/rays use
the untouched source mesh. No whole-board or whole-stone-field hull is used.
"""
import numpy as np
import trimesh
import mujoco
from scipy.spatial import ConvexHull
from scipy.optimize import linprog


def convex_mesh(vertices):
    hull = ConvexHull(vertices)
    mesh = trimesh.Trimesh(vertices=vertices, faces=hull.simplices, process=True)
    mesh.fix_normals()
    return mesh


def collision_pieces(mesh):
    for component in mesh.split(only_watertight=False):
        if component.is_convex:
            yield component
        elif component.is_watertight:
            center = component.vertices.mean(axis=0)
            distance = np.einsum('ij,ij->i', component.face_normals, center-component.triangles_center)
            if np.any(distance > 1e-8):
                normals = component.face_normals
                plane = np.einsum('ij,ij->i', normals, component.triangles_center)
                result = linprog([0., 0., 0., -1.],
                    A_ub=np.column_stack((normals, np.ones(len(normals)))), b_ub=plane,
                    bounds=[*zip(component.bounds[0], component.bounds[1]), (None, None)], method='highs')
                if not result.success or result.x[3] < -1e-8:
                    raise ValueError('Nonconvex mesh lacks a verified kernel point; no hull fallback is allowed')
                center = result.x[:3]
            pieces = []
            for triangle in component.triangles:
                points = np.vstack((triangle, center))
                volume = abs(np.linalg.det(points[:3]-center))/6
                if volume > 1e-12:
                    pieces.append(convex_mesh(points))
            total = sum(p.volume for p in pieces)
            if not np.isclose(total, component.volume, atol=1e-8, rtol=1e-6):
                raise ValueError('Tetrahedra do not preserve source volume')
            yield from pieces
        else:
            raise ValueError('Open surfaces require zero-thickness triangle collision, never solid prisms')


def add_mesh_geom(spec, body, mesh, name, *, collision=True, ray_visible=True):
    center = mesh.bounds.mean(0)
    asset = spec.add_mesh(name=name, uservert=(mesh.vertices-center).ravel().tolist(),
                          userface=mesh.faces.ravel().tolist())
    if not collision:
        asset.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        asset.maxhullvert = 0
    return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=asset.name,
                         pos=center, mass=0., group=0 if ray_visible else 4,
                         contype=1 if collision else 0, conaffinity=1 if collision else 0,
                         condim=3, friction=(1., .005, .0001), rgba=(.35, .4, .35, 1.))


class _Mesh:
    """Picklable vertices/faces/bounds: exactly the fields add_mesh_geom reads."""

    def __init__(self, mesh):
        self.vertices = np.asarray(mesh.vertices)
        self.faces = np.asarray(mesh.faces)
        self.bounds = np.asarray(mesh.bounds)


def plan_tile(tile):
    """Compute one tile's collision import as plain arrays, in spec order.

    This is the expensive part (splitting, convexity tests and the volume
    checked tetrahedralization), so it may run in a worker process. The plan is
    applied to the MjSpec by apply_tile_plan in tile order.
    """
    plan = []
    for i, mesh in enumerate(tile.meshes):
        name = f'terrain_{tile.row}_{tile.column}_{i}'
        components = list(mesh.split(only_watertight=False))
        if not mesh.is_watertight:
            # Keep every nondegenerate source triangle, including vertical faces.
            # Fixed vertex bodies make this a rigid static surface, not a deformable task.
            plan.append(('mesh', _Mesh(mesh), name+'_surface', dict(collision=False)))
            faces = mesh.faces[mesh.area_faces > 1e-14]
            plan.append(('flex', (np.asarray(mesh.vertices), np.asarray(faces)), name+'_triangles', {}))
        elif all(c.is_convex for c in components):
            # Keep every disconnected source box as its own collision piece.
            for j, component in enumerate(components):
                plan.append(('mesh', _Mesh(component), name+f'_{j}', {}))
        else:
            plan.append(('mesh', _Mesh(mesh), name+'_surface', dict(collision=False)))
            for j, piece in enumerate(collision_pieces(mesh)):
                plan.append(('mesh', _Mesh(piece), name+f'_piece_{j}', dict(ray_visible=False)))
    return plan


def apply_tile_plan(spec, body, plan):
    for kind, data, name, kwargs in plan:
        if kind == 'mesh':
            add_mesh_geom(spec, body, data, name, **kwargs)
            continue
        vertices, faces = data
        spec.add_flex(name=name, dim=2, radius=0.,
            vert=vertices.ravel().tolist(), vertbody=[body.name]*len(vertices),
            elem=faces.ravel().tolist(), contype=1, conaffinity=1, condim=3,
            friction=(1., .005, .0001), priority=0, group=4,
            selfcollide=mujoco.mjtFlexSelf.mjFLEXSELF_NONE)


def import_tile(spec, body, tile):
    apply_tile_plan(spec, body, plan_tile(tile))
