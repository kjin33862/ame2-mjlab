"""Native MuJoCo rebuild of source tiles (boxes, hfields, convex stone meshes).

Each source mesh component is classified from its own vertices, so the source
generators, RNG streams and seeds are untouched:

- ``box``: an 8-vertex rigid box (any orientation) -> box geom, exact.
- ``slab``: a zero-thickness source box (4 coplanar vertices) -> thin box whose
  top is the source rectangle (approximation: adds SLAB_THICKNESS below).
- ``sheared``: an 8-vertex prism whose top face is translated in xy (stones) ->
  upright box spanning the top face (approximation: vertical instead of
  leaning sides).
- ``capped``: a subdivided box whose top vertices were perturbed (climb walls,
  stones platform) -> box up to the lowest top vertex + rotated hfield cap on the
  subdivision grid (approximation: per-vertex xy jitter and world-vs-local z of
  the perturbation are ignored).
- ``hfield``: an open source heightfield grid -> hfield on the same grid,
  same cell diagonal (approximation: the source's slope-threshold vertex shifts
  that make vertical faces cannot be represented), or the source surface
  resampled at a finer pitch (vertical faces become ramps one pitch wide).
- ``stone_mesh``: the sheared stone prisms as exact 8-vertex convex meshes.

Tile hfields are enlarged by SEAM per side, and every box by SEAM/2 per face, so rays
landing exactly on a shared tile seam or shared box face still hit (the pinned
backend's BVH ray misses both neighbours there).

Anything else raises; there is no hull fallback.
"""
from dataclasses import dataclass, field
from itertools import combinations, product

import numpy as np

SLAB_THICKNESS = .05
HF_BASE = 1.
SEAM = 1e-4
FRICTION = (1., .005, .0001)


@dataclass
class NativeGeom:
    kind: str                     # 'box', 'hfield' or 'mesh'
    pos: np.ndarray
    rot: np.ndarray               # 3x3, columns are geom axes in world
    size: np.ndarray              # box half sizes, or hfield (rx, ry, elevation, base)
    source: str                   # classification label (see module doc)
    exact: bool
    data: np.ndarray | None = field(default=None, repr=False)   # hfield rows from +y to -y, cols from -x; mesh vertices


def _box_from_vertices(V, tol=1e-6):
    """Exact oriented box through 8 vertices, or None."""
    if len(V) != 8:
        return None
    scale = max(1., np.ptp(V, axis=0).max())
    for v0 in range(8):
        d = V - V[v0]
        for i, j, k in combinations([n for n in range(8) if n != v0], 3):
            e = d[[i, j, k]]
            n = np.linalg.norm(e, axis=1)
            if (n < tol).any():
                continue
            u = e/n[:, None]
            if max(abs(u[0] @ u[1]), abs(u[0] @ u[2]), abs(u[1] @ u[2])) > 1e-7:
                continue
            corners = np.array([V[v0]+a*e[0]+b*e[1]+c*e[2] for a, b, c in product((0, 1), repeat=3)])
            dist = np.linalg.norm(corners[:, None]-V[None], axis=2)
            if dist.min(1).max() < tol*scale and dist.min(0).max() < tol*scale:
                R = u.T.copy()
                if np.linalg.det(R) < 0:
                    R[:, 2] *= -1
                return NativeGeom('box', V.mean(0), R, n/2, 'box', True)
    return None


def _slab(V, tol=1e-9):
    """Zero-thickness horizontal rectangle (degenerate source box)."""
    if len(V) != 4 or np.ptp(V[:, 2]) > tol:
        return None
    box = _box_from_vertices(np.vstack([V, V-[0, 0, SLAB_THICKNESS]]))
    if box is None:
        return None
    box.source, box.exact = 'slab', False
    return box


def _sheared(V, tol=1e-9):
    """8-vertex prism with horizontal top/bottom, axis-aligned top rectangle."""
    if len(V) != 8:
        return None
    order = np.argsort(V[:, 2])
    bottom, top = V[order[:4]], V[order[4:]]
    if np.ptp(top[:, 2]) > tol or np.ptp(bottom[:, 2]) > tol:
        return None
    xs, ys = np.unique(np.round(top[:, 0], 9)), np.unique(np.round(top[:, 1], 9))
    if len(xs) != 2 or len(ys) != 2:
        return None
    z0, z1 = bottom[0, 2], top[0, 2]
    if z1-z0 < 1e-9:
        return None
    half = np.array([(xs[1]-xs[0])/2, (ys[1]-ys[0])/2, (z1-z0)/2])
    pos = np.array([xs.mean(), ys.mean(), (z0+z1)/2])
    return NativeGeom('box', pos, np.eye(3), half, 'sheared', False)


def _cluster(values, rel=1e-3):
    """Sorted centers of 1-D values grouped within rel * range."""
    v = np.sort(values)
    tol = rel*max(np.ptp(v), 1e-9)
    groups = np.split(v, np.flatnonzero(np.diff(v) > tol)+1)
    return np.array([g.mean() for g in groups])


def _capped(mesh):
    """Subdivided box with perturbed top -> box + hfield cap in the box frame."""
    normals = np.round(mesh.face_normals, 6)
    dirs, counts = np.unique(normals, axis=0, return_counts=True)
    exact = []
    for d in dirs[counts >= 8][np.argsort(-counts[counts >= 8])]:
        if all(d @ k < 1-1e-6 for k in exact):   # merge rounding-split clusters
            exact.append(d)
    exact = np.array(exact)
    if len(exact) < 5:
        return None
    bottom = exact[np.argmin(exact[:, 2])]
    sides = [d for d in exact if abs(d @ bottom) < 1e-4]
    if bottom[2] > -.5 or len(sides) != 4:
        return None
    # Bottom face = faces whose normal is the bottom direction (unperturbed);
    # refine the axis from their unrounded normals.
    on_bottom = mesh.face_normals @ (bottom/np.linalg.norm(bottom)) > 1-1e-8
    z = -mesh.face_normals[on_bottom].mean(0); z /= np.linalg.norm(z)
    x = sides[0]/np.linalg.norm(sides[0]); x -= (x @ z)*z; x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    V = np.asarray(mesh.vertices)
    c0 = V.mean(0)
    L = (V-c0) @ R
    base = L[np.unique(mesh.faces[on_bottom])]
    zb = base[:, 2].mean()
    if np.ptp(base[:, 2]) > 1e-9*max(1., np.ptp(V)):
        return None
    gx, gy = _cluster(base[:, 0]), _cluster(base[:, 1])
    if len(gx) < 3 or len(gx)*len(gy) != len(base):
        return None
    zmid = (zb+L[:, 2].max())/2
    upper = L[L[:, 2] > zmid]
    H = np.full((len(gx), len(gy)), -np.inf)
    cell = min(np.diff(gx).min(), np.diff(gy).min())
    for p in upper:
        i, j = np.argmin(abs(gx-p[0])), np.argmin(abs(gy-p[1]))
        if abs(gx[i]-p[0]) < cell/4 and abs(gy[j]-p[1]) < cell/4:
            H[i, j] = max(H[i, j], p[2])
    if not np.isfinite(H).all():
        return None
    hx, hy = (gx[-1]-gx[0])/2, (gy[-1]-gy[0])/2
    cx, cy = (gx[-1]+gx[0])/2, (gy[-1]+gy[0])/2
    lo, hi = H.min(), H.max()
    to_world = lambda p: c0+R @ p
    box_half = np.array([hx, hy, (lo-zb)/2])
    geoms = [NativeGeom('box', to_world(np.array([cx, cy, (zb+lo)/2])), R, box_half, 'capped', False)]
    # The cap's solid base reaches the box bottom (it overlaps the box): with a thin base, a
    # body pressed deeper than half the cap prism's height is pushed down through the cap
    # (minimum-penetration direction flips) and fights the box; see docs/parity.md.
    if hi-lo > 1e-9:
        data = ((H-lo)/(hi-lo)).T[::-1]
        geoms.append(NativeGeom('hfield', to_world(np.array([cx, cy, lo])), R,
                                np.array([hx, hy, hi-lo, max(lo-zb, 1e-4)]), 'capped', False, data))
    return geoms


def source_height_grid(sub, difficulty, seed):
    """The source int16 heightfield (with border) in metres, i along x.

    Replicates the height_field_to_mesh wrapper around the undecorated generator
    with the same per-tile seed; callers verify it against the source mesh.
    """
    from copy import deepcopy
    from .allocation import numpy_seed
    cfg = deepcopy(sub)
    func = cfg.function.__wrapped__
    width = int(cfg.size[0]/cfg.horizontal_scale)+1
    length = int(cfg.size[1]/cfg.horizontal_scale)+1
    border = int(cfg.border_width/cfg.horizontal_scale)+1
    heights = np.zeros((width, length), dtype=np.int16)
    cfg.size = tuple(d*cfg.horizontal_scale for d in (width-2*border, length-2*border))
    with numpy_seed(seed):
        heights[border:-border, border:-border] = func(difficulty, cfg)
    return heights, cfg.horizontal_scale, cfg.vertical_scale, cfg.slope_threshold


def _heightfield(mesh, grid):
    """Source heightfield mesh -> hfield on the same grid (verified against the mesh)."""
    import trimesh
    from .height_field import convert_height_field_to_mesh
    heights, h, v, slope = grid
    vertices, faces = convert_height_field_to_mesh(heights, h, v, slope)
    rebuilt = trimesh.Trimesh(vertices=vertices, faces=faces)
    offset = mesh.bounds[0]-rebuilt.bounds[0]
    if not (np.array_equal(rebuilt.faces, mesh.faces)
            and np.allclose(rebuilt.vertices+offset, mesh.vertices, atol=1e-5, rtol=0)):
        raise ValueError('Regenerated height grid does not reproduce the source mesh')
    n_x, n_y = heights.shape
    Z = heights.astype(float)*v
    flat_x, flat_y = np.meshgrid(np.arange(n_x)*h, np.arange(n_y)*h, indexing='ij')
    shifted = int(((abs(vertices[:, 0]-flat_x.ravel()) > 1e-6) | (abs(vertices[:, 1]-flat_y.ravel()) > 1e-6)).sum())
    lo, hi = Z.min(), Z.max()
    elev = max(hi-lo, 1e-4)
    rx, ry = (n_x-1)*h/2, (n_y-1)*h/2
    g = NativeGeom('hfield', np.array([offset[0]+rx, offset[1]+ry, lo]), np.eye(3),
                   np.array([rx, ry, elev, HF_BASE]), 'hfield', shifted == 0, ((Z-lo)/elev).T[::-1])
    g.shifted_vertices = shifted
    return [g]


def _resampled(mesh, base, pitch):
    """Source surface sampled by vertical rays on a finer grid over the same footprint."""
    from scipy import ndimage
    from .flat_patches import MeshRaycaster
    rx, ry = base.size[:2]
    x0, y0 = base.pos[0]-rx, base.pos[1]-ry
    nx, ny = int(round(2*rx/pitch))+1, int(round(2*ry/pitch))+1
    X, Y = np.meshgrid(x0+np.arange(nx)*pitch, y0+np.arange(ny)*pitch, indexing='ij')
    Z = MeshRaycaster(mesh).heights(np.stack([X.ravel(), Y.ravel()], 1)).astype(float).reshape(nx, ny)
    missing = int((~np.isfinite(Z)).sum())
    if missing:   # source mesh gaps (shifted border vertices): nearest sampled height
        Z = Z[tuple(ndimage.distance_transform_edt(~np.isfinite(Z), return_distances=False, return_indices=True))]
    lo, hi = Z.min(), Z.max()
    elev = max(hi-lo, 1e-4)
    g = NativeGeom('hfield', np.array([base.pos[0], base.pos[1], lo]), np.eye(3),
                   np.array([rx, ry, elev, HF_BASE]), 'hfield', False, ((Z-lo)/elev).T[::-1])
    g.shifted_vertices, g.pitch, g.filled_samples = base.shifted_vertices, pitch, missing
    return [g]


STONE_PIT_DEPTH = .5
STONES_BASE = 2.      # solid depth under the stones hfield's lowest level (pit bottom); parity.md


def _stones_hfield(mesh, pitch):
    """All stones of a tile as one hfield sampled from the source stone surface.

    Tops are exact at the samples; sides become ramps one pitch wide (no lean).
    Where the source has no stone surface (gaps), the hfield drops to
    STONE_PIT_DEPTH below the lowest stone top; a source floor box, if present,
    is kept as a box and lies above that pit bottom.
    """
    from .flat_patches import MeshRaycaster
    lo, hi = mesh.bounds[0], mesh.bounds[1]
    nx, ny = int(np.ceil((hi[0]-lo[0])/pitch))+1, int(np.ceil((hi[1]-lo[1])/pitch))+1
    rx, ry = (nx-1)*pitch/2, (ny-1)*pitch/2
    cx, cy = (lo[0]+hi[0])/2, (lo[1]+hi[1])/2
    X, Y = np.meshgrid(cx-rx+np.arange(nx)*pitch, cy-ry+np.arange(ny)*pitch, indexing='ij')
    Z = MeshRaycaster(mesh).heights(np.stack([X.ravel(), Y.ravel()], 1)).astype(float).reshape(nx, ny)
    finite = np.isfinite(Z)
    bottom = Z[finite].min()-STONE_PIT_DEPTH
    Z = np.where(finite, Z, bottom)
    top = Z.max()
    elev = max(top-bottom, 1e-4)
    g = NativeGeom('hfield', np.array([cx, cy, bottom]), np.eye(3), np.array([rx, ry, elev, STONES_BASE]),
                   'stones_hfield', False, ((Z-bottom)/elev).T[::-1])
    g.pitch, g.gap_fraction = pitch, float(1-finite.mean())
    return [g]


LITE_PIT_DEPTH = .30   # terrain profile 'lite': gaps and sunk stones end this far below the walking surface
SUNK_SPLIT = -.75      # source stone tops: normal |z| <= .06, sunk -1.5 +- .06, raised +1.5 +- .06


LITE_EDGE_DILATION = .5   # stone tops cover vertices within this fraction of a pitch (edge-centred sampling)


def _edge_centred(Z, faces, x0, y0, pitch, grow):
    """Edge-centred stone tops on the vertex grid, without closing any source gap.

    Each non-sunk stone top face (xa, xb, ya, yb, z), grown by ``grow`` per side, sets the
    vertices it covers to its top height (the highest stone wins). Where this makes vertices of
    two different stones neighbours along an hfield triangle edge (x, y or the (i,j)-(i+1,j+1)
    diagonal) and at least one of them lies outside its own top face, the grown vertex farther
    from its face reverts to the source sample, so every gap keeps at least one gap vertex.
    """
    nx, ny = Z.shape
    label = np.full((nx, ny), -1)
    best = np.full((nx, ny), -np.inf)
    dist = np.zeros((nx, ny))                     # how far outside its own top face a vertex is
    xs, ys = x0+np.arange(nx)*pitch, y0+np.arange(ny)*pitch
    for k, (xa, xb, ya, yb, z) in enumerate(faces):
        if z <= SUNK_SPLIT:
            continue
        i0, i1 = max(int(np.ceil((xa-grow-x0)/pitch-1e-9)), 0), min(int(np.floor((xb+grow-x0)/pitch+1e-9)), nx-1)
        j0, j1 = max(int(np.ceil((ya-grow-y0)/pitch-1e-9)), 0), min(int(np.floor((yb+grow-y0)/pitch+1e-9)), ny-1)
        if i0 > i1 or j0 > j1:
            continue
        cell = np.s_[i0:i1+1, j0:j1+1]
        out = np.maximum.outer(np.maximum(np.maximum(xa-xs[i0:i1+1], xs[i0:i1+1]-xb), 0),
                               np.maximum(np.maximum(ya-ys[j0:j1+1], ys[j0:j1+1]-yb), 0))
        take = z > best[cell]
        best[cell] = np.where(take, z, best[cell])
        label[cell] = np.where(take, k, label[cell])
        dist[cell] = np.where(take, out, dist[cell])
    grown = (label >= 0) & (dist > 0)
    revert = np.zeros_like(grown)
    for di, dj in ((1, 0), (0, 1), (1, 1)):
        a = np.s_[:nx-di, :ny-dj]; b = np.s_[di:, dj:]
        la, lb = label[a], label[b]
        clash = (la >= 0) & (lb >= 0) & (la != lb) & (grown[a] | grown[b])
        pick_a = clash & grown[a] & (~grown[b] | (dist[a] >= dist[b]))
        revert[a] |= pick_a
        revert[b] |= clash & ~pick_a
    use = (label >= 0) & ~revert
    out = Z.copy()
    out[use] = np.where(np.isfinite(Z[use]), np.maximum(Z[use], best[use]), best[use])
    return out


def _stones_hfield_lite(mesh, pitch, pit_depth=LITE_PIT_DEPTH, edge_dilation=LITE_EDGE_DILATION):
    """Terrain profile 'lite': one stones hfield per tile with a shallow pit (docs/terrain_profiles.md).

    Vertices on the same grid as _stones_hfield. Edge-centred sampling: a vertex takes the top
    height of the highest stone whose top face, grown by ``edge_dilation`` x pitch per side,
    contains it, so stone edges fall within +-pitch/2 of the source edge with no bias (with
    0 a vertex is stone only inside the top face and every edge recedes by 0..1 pitch). Other
    vertices keep the source surface sampled by vertical rays. Everything below ``pit_depth``
    under the walking surface (the lowest top of the non-sunk stones) -- gaps, sunk stones,
    rays that hit a sheared stone side deep in a gap -- is clamped to that pit bottom, so no
    stone column is deeper than ``pit_depth`` below its neighbours' tops. Raised stones are kept.
    """
    from .flat_patches import MeshRaycaster
    faces = []
    for c in mesh.split(only_watertight=False):
        V = np.asarray(c.vertices)
        t = V[V[:, 2] > V[:, 2].max()-1e-9]
        faces.append((t[:, 0].min(), t[:, 0].max(), t[:, 1].min(), t[:, 1].max(), V[:, 2].max()))
    faces = np.array(faces)
    tops = faces[:, 4]
    walking = tops[tops > SUNK_SPLIT].min()
    lo, hi = mesh.bounds[0], mesh.bounds[1]
    nx, ny = int(np.ceil((hi[0]-lo[0])/pitch))+1, int(np.ceil((hi[1]-lo[1])/pitch))+1
    rx, ry = (nx-1)*pitch/2, (ny-1)*pitch/2
    cx, cy = (lo[0]+hi[0])/2, (lo[1]+hi[1])/2
    x0, y0 = cx-rx, cy-ry
    X, Y = np.meshgrid(x0+np.arange(nx)*pitch, y0+np.arange(ny)*pitch, indexing='ij')
    Z = MeshRaycaster(mesh).heights(np.stack([X.ravel(), Y.ravel()], 1)).astype(float).reshape(nx, ny)
    if edge_dilation:
        Z = _edge_centred(Z, faces, x0, y0, pitch, edge_dilation*pitch)
    finite = np.isfinite(Z)
    bottom = walking-pit_depth
    Z = np.where(finite & (Z > bottom), Z, bottom)
    top = Z.max()
    elev = max(top-bottom, 1e-4)
    g = NativeGeom('hfield', np.array([cx, cy, bottom]), np.eye(3), np.array([rx, ry, elev, STONES_BASE]),
                   'stones_hfield', False, ((Z-bottom)/elev).T[::-1])
    g.pitch, g.gap_fraction, g.walking_surface = pitch, float(1-finite.mean()), float(walking)
    return [g]


PROFILES = ('exact', 'lite')


def _is_stone_field(mesh):
    comps = mesh.split(only_watertight=False)
    return len(comps) > 8 and all(len(c.vertices) == 8 and _box_from_vertices(np.asarray(c.vertices, float)) is None
                                  and _sheared(np.asarray(c.vertices, float)) is not None for c in comps[:16])


def _degenerate_slab(V):
    unique = np.unique(np.round(V, 9), axis=0)
    return _slab(unique) if len(unique) == 4 else None


def _stone_mesh(V):
    """Exact convex 8-vertex stone (only for components _sheared recognises)."""
    if _sheared(V) is None:
        return None
    c = V.mean(0)
    return NativeGeom('mesh', c, np.eye(3), np.zeros(3), 'stone_mesh', True, V-c)


def native_tile(meshes, grid=None, pitch=.1, stones='mesh', stones_pitch=.025, profile='exact'):
    """Convert one tile's source meshes to native geoms; raises on anything unrecognized.

    ``grid`` is source_height_grid(...) for heightfield families. ``pitch`` < 0.1
    resamples heightfields from the source surface. ``stones`` is 'mesh' (exact),
    'box' (upright box spanning the top face) or 'hfield' (one hfield per stone field,
    resampled at ``stones_pitch``; gaps without a floor get a pit bottom).
    ``profile`` 'lite' builds every stone field with _stones_hfield_lite (``stones`` must be
    'hfield'); all other source pieces are converted exactly as in 'exact' (docs/terrain_profiles.md).
    """
    if stones not in ('mesh', 'box', 'hfield'):
        raise ValueError(stones)
    if profile not in PROFILES:
        raise ValueError(profile)
    if profile == 'lite' and stones != 'hfield':
        raise ValueError("terrain profile 'lite' builds stones as hfields (stones='hfield')")
    out = []
    for mesh in meshes:
        V = np.asarray(mesh.vertices, dtype=float)
        if stones == 'hfield' and mesh.is_watertight and _is_stone_field(mesh):
            out += _stones_hfield_lite(mesh, stones_pitch) if profile == 'lite' else _stones_hfield(mesh, stones_pitch)
            continue
        if not mesh.is_watertight:
            g = _degenerate_slab(V) if len(V) <= 8 else None
            if g is not None:
                out.append(g)
                continue
            if grid is None:
                raise ValueError('Open source mesh without a source height grid')
            base = _heightfield(mesh, grid)
            out += base if pitch >= grid[1]-1e-12 else _resampled(mesh, base[0], pitch)
            continue
        for comp in mesh.split(only_watertight=False):
            V = np.asarray(comp.vertices, dtype=float)
            g = _box_from_vertices(V) or (_stone_mesh(V) if stones == 'mesh' else _sheared(V)) or _degenerate_slab(V)
            if g is not None:
                out.append(g)
                continue
            g = _capped(comp)
            if g is None:
                raise ValueError(f'Unrecognized closed source component ({len(V)} vertices)')
            out += g
    return out


def native_from_plan(cfg, family, difficulty, seed, row, column, pitch=.1, stones='mesh', stones_pitch=.025,
                     profile='exact'):
    """Generate the source tile (unchanged) and its native rebuild."""
    from .allocation import generate_tile
    from .geometry import HfTerrainBaseCfg
    tile = generate_tile(cfg, family, difficulty, seed, row, column)
    sub = cfg.sub_terrains[family]
    grid = source_height_grid(sub, difficulty, seed) if isinstance(sub, HfTerrainBaseCfg) else None
    return tile, native_tile(tile.meshes, grid, pitch, stones, stones_pitch, profile)


RGBA = dict(box=(.55, .62, .55, 1), sheared=(.85, .65, .35, 1), slab=(.85, .4, .35, 1), capped=(.85, .65, .35, 1),
            stone_mesh=(.85, .65, .35, 1), stones_hfield=(.85, .65, .35, 1), capped_hfield=(.95, .78, .3, 1), hfield=(.5, .56, .72, 1))


def tile_spec(geoms):
    """A small MjSpec holding one tile's native geoms in its worldbody (attach per tile)."""
    import mujoco
    spec = mujoco.MjSpec()
    for k, g in enumerate(geoms):
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(g.rot).ravel())
        rgba = RGBA['capped_hfield' if (g.kind == 'hfield' and g.source == 'capped') else g.source]
        common = dict(pos=g.pos, quat=quat, friction=FRICTION, condim=3, contype=1, conaffinity=1, group=0,
                      priority=0, mass=0., rgba=rgba)
        if g.kind == 'box':
            # +SEAM/2 per face: boxes sharing a face (tile seams, ground/plateau joints) overlap by
            # SEAM, because the backend's BVH ray misses a ray lying exactly on a shared face.
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=np.asarray(g.size)+SEAM/2, **common)
        elif g.kind == 'hfield':
            size = np.array(g.size, dtype=float)
            if g.source == 'hfield':
                size[:2] += SEAM
            nrow, ncol = g.data.shape
            # g.data rows run from +y (XML `elevation` order); MjSpec userdata rows run from -y.
            spec.add_hfield(name=f'h{k}', size=size, nrow=nrow, ncol=ncol, userdata=g.data[::-1].ravel().tolist())
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=f'h{k}', **common)
        elif g.kind == 'mesh':
            spec.add_mesh(name=f'm{k}', uservert=g.data.ravel().tolist())
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'm{k}', **common)
        else:
            raise ValueError(g.kind)
    return spec


SURFACE_PITCH = .05


def surface_grid(geoms, x0, y0, nx, ny, pitch=SURFACE_PITCH):
    """Top surface of a tile's native geoms on cell centres, and the solid under it (diagnostics only).

    Heights are ray-cast straight down (CPU MuJoCo) at the centre of each pitch cell, offset by
    a few tenths of a millimetre so no ray lies exactly on an hfield grid line. For each hit the
    underside of the hit geom is found by a ray up from below against that geom only: a box's
    bottom face; an hfield counts as solid all the way down (-inf), since nothing may lie under
    one. Cells without terrain are NaN in both. Returns float32 (top, underside), (nx, ny), i along x.
    """
    import mujoco
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name='terrain')
    spec.attach(tile_spec(geoms), prefix='t_', frame=spec.worldbody.add_frame())
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    top = max(float(d.geom_xpos[:, 2].max()+m.geom_rbound.max()), 1.)+1.
    low = float(d.geom_xpos[:, 2].min()-m.geom_rbound.max())-1.
    gid = np.zeros(1, np.int32)
    down, up = np.array([0., 0., -1.]), np.array([0., 0., 1.])
    p = np.array([0., 0., top]); q = np.array([0., 0., low])
    surface = np.full((nx, ny), np.nan, np.float32)
    under = np.full((nx, ny), np.nan, np.float32)
    HF = mujoco.mjtGeom.mjGEOM_HFIELD
    for i in range(nx):
        p[0] = q[0] = x0+(i+.5)*pitch+3e-4
        for j in range(ny):
            p[1] = q[1] = y0+(j+.5)*pitch+4e-4
            dist = mujoco.mj_ray(m, d, p, down, None, 1, -1, gid)
            if dist < 0:
                continue
            surface[i, j] = top-dist
            g = int(gid[0])
            if m.geom_type[g] == HF:
                under[i, j] = -np.inf
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                u = mujoco.mj_rayMesh(m, d, g, q, up)
            else:
                u = mujoco.mju_rayGeom(d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g], q, up, int(m.geom_type[g]))
            under[i, j] = low+u if u >= 0 else surface[i, j]
    return surface, under
