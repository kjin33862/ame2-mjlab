"""Runtime override: MuJoCo-Warp's pair table without static terrain-terrain pairs.

The pinned backend's ``put_model`` (io.py) enumerates every geom pair with
``np.triu_indices(ngeom, k=1)`` and only then drops the pairs that can never collide. One
of its rules is ``self_collision``: two geoms welded to the same body (all static terrain
geoms are welded to the world) are always dropped unless an explicit <pair> or a collision
sensor names them. With exact stone geoms the board has ~68k geoms, 2.3e9 pairs, and
``put_model`` runs out of host memory (docs/parity.md).

This override hands ``put_model`` a numpy proxy whose ``triu_indices`` returns the same
upper-triangular pairs in the same order, minus the pairs whose geoms share a weld body.
Every later filter (contype/conaffinity, parent-child, <exclude>) then runs unchanged, so
``nxn_geom_pair_filtered``, ``nxn_pairid_filtered`` and ``geom_pair_type_count`` (all the
NXN broadphase reads) are identical to the default; scripts/tools/check_static_pairs.py checks
this and the contacts on a small model. The unfiltered ``nxn_geom_pair`` / ``nxn_pairid``
shrink accordingly; only the SAP broadphases index them, so the model is pinned to NXN.

Refused (falls back to nothing: raises) when the model has explicit <pair>s or collision
sensors, whose indices assume the full table. No installed file is edited.
"""
import numpy as np

_COLLISION_SENSORS = ('mjSENS_GEOMDIST', 'mjSENS_GEOMNORMAL', 'mjSENS_GEOMFROMTO')


def candidate_pairs(mjm):
    """Upper-triangular (i < j) geom pairs in np.triu_indices order, minus same-weld-body pairs."""
    weld = mjm.body_weldid[mjm.geom_bodyid]
    n = mjm.ngeom
    static = weld == 0
    dyn = np.flatnonzero(~static)
    g1, g2 = [], []
    # pairs with a dynamic geom: (dyn i, any j > i) and (static i, dyn j > i)
    for i in dyn:
        j = np.arange(i+1, n)
        j = j[weld[j] != weld[i]]
        g1.append(np.full(len(j), i)); g2.append(j)
    for j in dyn:
        i = np.flatnonzero(static[:j])
        g1.append(i); g2.append(np.full(len(i), j))
    g1 = np.concatenate(g1).astype(np.int64) if g1 else np.zeros(0, np.int64)
    g2 = np.concatenate(g2).astype(np.int64) if g2 else np.zeros(0, np.int64)
    order = np.lexsort((g2, g1))
    return g1[order], g2[order]


class _NumpyProxy:
    def __init__(self, mjm):
        self._mjm = mjm

    def __getattr__(self, name):
        return getattr(np, name)

    def triu_indices(self, n, k=0, m=None):
        if n != self._mjm.ngeom or k != 1 or m is not None:
            return np.triu_indices(n, k, m)
        return candidate_pairs(self._mjm)


def check_supported(mjm):
    import mujoco
    if mjm.npair:
        raise ValueError('static pair filter: explicit <pair>s index the full pair table')
    bad = {int(getattr(mujoco.mjtSensor, s)) for s in _COLLISION_SENSORS if hasattr(mujoco.mjtSensor, s)}
    if any(int(t) in bad for t in mjm.sensor_type):
        raise ValueError('static pair filter: collision sensors index the full pair table')


_installed = None


def install():
    """Wrap mujoco_warp.put_model (the name mjlab calls) with the reduced pair enumeration."""
    global _installed
    import mujoco_warp
    from mujoco_warp._src import io
    from mujoco_warp._src.types import BroadphaseType
    if _installed is not None:
        return
    if not hasattr(io, 'np') or io.np is not np:
        raise RuntimeError('MuJoCo-Warp layout changed: io.np is not numpy')
    original = io.put_model

    def put_model(mjm):
        check_supported(mjm)
        io.np = _NumpyProxy(mjm)
        try:
            m = original(mjm)
        finally:
            io.np = np
        m.opt.broadphase = BroadphaseType.NXN       # SAP kernels index the full table
        return m

    put_model.__wrapped__ = original
    mujoco_warp.put_model = put_model
    _installed = original


def uninstall():
    global _installed
    import mujoco_warp
    if _installed is not None:
        mujoco_warp.put_model = _installed
        _installed = None
