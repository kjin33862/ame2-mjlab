"""Runtime override of MuJoCo-Warp's per geom-hfield contact cap (physics correctness fix).

The pinned backend keeps at most ``MJ_MAXCONPAIR`` (= MuJoCo's mjMAXCONPAIR, 50) candidate
contacts per geom-hfield pair. Once that many hfield prisms touch a geom, the remaining
cells are skipped (with a printf warning per skipped cell). On the native stones hfield
(0.025 m) a lying G1 torso/thigh capsule covers more cells than that, loses support over
part of its length and falls through the terrain (docs/parity.md, stage 8).

The hfield kernel is generated lazily by ``collision_convex.ccd_hfield_kernel_builder``,
which reads the module globals ``MJ_MAXCONPAIR``, ``vec_maxconpair`` and ``mat_maxconpair``
at code generation. Setting them on the imported module before the first collision call
raises the cap without editing installed files. Contact-sensor code (sensor.py) keeps its own
copy; this task disables native sensors.

Only the number of candidate prisms changes: every prism is still tested, and the contact
reduction that follows is unchanged. Terrain, rewards and learning settings are untouched.
"""
HFIELD_MAX_CONTACTS = 384


def apply_hfield_contact_cap(n=HFIELD_MAX_CONTACTS):
    """Set the cap; must run before any hfield collision kernel is built in this process."""
    import warp as wp
    from mujoco_warp._src import collision_convex as cc
    from mujoco_warp._src import warp_util
    if cc.MJ_MAXCONPAIR == n:
        return n
    built = [k for k in warp_util._KERNEL_CACHE if k and k[-1] == hash('ccd_hfield_kernel_builder')]
    if built:
        raise RuntimeError('hfield collision kernels were already built with the old contact cap')
    for name in ('MJ_MAXCONPAIR', 'vec_maxconpair', 'mat_maxconpair'):
        if not hasattr(cc, name):
            raise RuntimeError(f'MuJoCo-Warp layout changed: collision_convex.{name} missing')
    cc.MJ_MAXCONPAIR = n
    cc.vec_maxconpair = wp.types.vector(length=n, dtype=float)
    cc.mat_maxconpair = wp.types.matrix(shape=(n, 3), dtype=float)
    return n


def current_hfield_contact_cap():
    from mujoco_warp._src import collision_convex as cc
    return cc.MJ_MAXCONPAIR
