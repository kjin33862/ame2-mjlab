"""Per-tile identity evidence: serial reference build vs the parallel tile build.

Each tile is imported into its own MjSpec, compiled, and digested (every compiled
model array, element names, spawn origin and target patches). Tiles whose import
raises record the exception instead.

  # serial reference, e.g. a checkout of the previous commit:
  PYTHONPATH=<ref>/src .venv/bin/python scripts/tools/tile_identity.py serial logs/stage8/tiles_serial.json
  # parallel path of this checkout (workers spawned, nice 10, plan pickled):
  .venv/bin/python scripts/tools/tile_identity.py parallel logs/stage8/tiles_parallel.json
  .venv/bin/python scripts/tools/tile_identity.py compare logs/stage8/tiles_serial.json logs/stage8/tiles_parallel.json

Outputs belong in ignored logs/.
"""
from copy import deepcopy
import hashlib
import json
import pickle
import sys
import time

import numpy as np


def model_digest(model):
    import mujoco
    h = hashlib.sha256()
    for name in sorted(dir(model)):
        if name.startswith('_'):
            continue
        try:
            value = getattr(model, name)
        except Exception:
            continue
        if isinstance(value, np.ndarray):
            h.update(name.encode()); h.update(np.ascontiguousarray(value).tobytes())
    names = [model.geom(i).name for i in range(model.ngeom)] + [model.mesh(i).name for i in range(model.nmesh)] \
        + [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, i) for i in range(model.nflex)]
    h.update('\n'.join(names).encode())
    return h.hexdigest(), dict(ngeom=int(model.ngeom), nmesh=int(model.nmesh), nflexelem=int(model.nflexelem))


def spec_digest(spec):
    """Digest of everything the importer writes, before compilation."""
    h = hashlib.sha256()

    def put(*values):
        for v in values:
            h.update(v.encode() if isinstance(v, str) else np.ascontiguousarray(np.asarray(list(v) if hasattr(v, "__len__") and not isinstance(v, np.ndarray) else v)).tobytes())
    for m in spec.meshes:
        put(m.name, m.uservert, m.userface, str(m.inertia), str(m.maxhullvert))
    for g in spec.geoms:
        put(g.name, str(g.type), g.pos, g.quat, g.size, g.meshname, g.mass, g.group, g.contype, g.conaffinity,
            g.condim, g.friction, g.rgba, g.priority)
    for f in spec.flexes:
        put(f.name, f.dim, f.radius, f.vert, f.elem, list(f.vertbody), f.contype, f.conaffinity, f.condim,
            f.friction, f.priority, f.group, str(f.selfcollide))
    return h.hexdigest(), dict(meshes=len(spec.meshes), geoms=len(spec.geoms), flexes=len(spec.flexes))


def tile_record(entry, origin, patches, apply):
    import mujoco
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name='terrain')
    apply(spec, body)
    sdigest, counts = spec_digest(spec)
    record = dict(row=entry[0], column=entry[1], family=entry[2], spec=sdigest, counts=counts,
                  origin=hashlib.sha256(np.asarray(origin).tobytes()).hexdigest(),
                  patches=hashlib.sha256(np.asarray(patches).tobytes()).hexdigest())
    try:
        record['model'] = model_digest(spec.compile())[0]
    except Exception as e:  # recorded identically for both builds; spec digest still compared
        record['compile_error'] = repr(e)
    return record


def serial_job(cfg, entry):
    from ame2_mjlab.terrains.allocation import generate_tile
    from ame2_mjlab.terrains.collision import import_tile
    row, column, family, difficulty, seed = entry
    try:
        tile = generate_tile(cfg, family, difficulty, seed, row, column)
        return tile_record(entry, tile.origin, tile.target_patches, lambda s, b: import_tile(s, b, tile))
    except Exception as e:
        return dict(row=row, column=column, family=family, error=repr(e))


def parallel_job(args):
    from ame2_mjlab.terrains import parallel
    from ame2_mjlab.terrains.collision import apply_tile_plan
    cfg, entry = args
    try:
        row, column, origin, patches, plan = pickle.loads(pickle.dumps(parallel._build(args)))
        return tile_record(entry, origin, patches, lambda s, b: apply_tile_plan(s, b, plan))
    except Exception as e:
        return dict(row=entry[0], column=entry[1], family=entry[2], error=repr(e))


def build(mode, path):
    import ame2_mjlab
    from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1
    from ame2_mjlab.terrains.allocation import tile_plan
    cfg = deepcopy(AME2_TERRAINS_CFG_G1)
    started = time.perf_counter()
    if mode == 'serial':
        records = [serial_job(cfg, entry) for entry in tile_plan(cfg)]
    else:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        from ame2_mjlab.terrains import parallel
        with ProcessPoolExecutor(parallel.default_workers(), mp_context=multiprocessing.get_context('spawn'),
                                 initializer=parallel._init_worker, initargs=(None,)) as pool:
            records = list(pool.map(parallel_job, [(cfg, e) for e in tile_plan(cfg)], chunksize=1))
    out = dict(mode=mode, source=ame2_mjlab.__file__, seconds=time.perf_counter()-started, tiles=records)
    with open(path, 'w') as f:
        json.dump(out, f, indent=0)
    print(mode, 'tiles', len(records), 'errors', sum('error' in r for r in records), 'seconds', round(out['seconds'], 1))


def compare(a_path, b_path):
    a, b = (json.load(open(p)) for p in (a_path, b_path))
    assert len(a['tiles']) == len(b['tiles']) == 600, 'expected 600 tiles in both builds'
    same = sum(x == y for x, y in zip(a['tiles'], b['tiles']))
    differing = [(x['row'], x['column']) for x, y in zip(a['tiles'], b['tiles']) if x != y]
    errors = [(x['row'], x['column'], x['family'], x['error']) for x in a['tiles'] if 'error' in x]
    print(json.dumps(dict(a=a['source'], b=b['source'], identical_records=same, differing=differing,
                          built_identical=sum(x == y and 'error' not in x for x, y in zip(a['tiles'], b['tiles'])),
                          errors_in_both=errors), indent=1))
    return not differing


if __name__ == '__main__':
    if sys.argv[1] == 'compare':
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    build(sys.argv[1], sys.argv[2])
