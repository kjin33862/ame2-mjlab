"""Parallel tile generation and collision planning with a fixed output order.

Each tile is generated from its own seed in tile_plan (unchanged), so tiles are
independent. Workers return plain arrays; the parent applies them to the MjSpec
in tile_plan order, so the spec matches the serial build. Workers are spawned
(not forked), lowered to nice 10 and single-threaded.

AME2_TERRAIN_WORKERS selects the worker count; 0 or 1 builds serially.
"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os

from .allocation import generate_tile, tile_plan
from .collision import plan_tile


def _init_worker(kernel_cache_dir):
    os.nice(10)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    import torch
    torch.set_num_threads(1)
    if kernel_cache_dir:
        import warp as wp
        wp.config.kernel_cache_dir = kernel_cache_dir


def _build(args):
    cfg, (row, column, family, difficulty, seed) = args
    tile = generate_tile(cfg, family, difficulty, seed, row, column)
    return row, column, tile.origin, tile.target_patches, plan_tile(tile)


def default_workers():
    value = os.environ.get('AME2_TERRAIN_WORKERS')
    if value is not None:
        return int(value)
    return max(1, min(16, (os.cpu_count() or 1)-2))


def board_plans(cfg, workers=None):
    """Yield (row, column, origin, target_patches, collision_plan) in tile_plan order."""
    workers = default_workers() if workers is None else workers
    jobs = [(cfg, entry) for entry in tile_plan(cfg)]
    if workers <= 1 or len(jobs) <= 1:
        yield from map(_build, jobs)
        return
    import warp as wp
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context, initializer=_init_worker,
                             initargs=(wp.config.kernel_cache_dir,)) as pool:
        # map preserves submission order regardless of completion order.
        yield from pool.map(_build, jobs, chunksize=1)


def _build_native(args):
    cfg, (row, column, family, difficulty, seed), pitch, stones, stones_pitch, profile = args
    from .native import native_from_plan, surface_grid, SURFACE_PITCH
    tile, geoms = native_from_plan(cfg, family, difficulty, seed, row, column, pitch=pitch, stones=stones,
                                   stones_pitch=stones_pitch, profile=profile)
    # Diagnostics only (tunnelling detection): the native top surface of this tile.
    n = int(round(cfg.size[0]/SURFACE_PITCH)), int(round(cfg.size[1]/SURFACE_PITCH))
    x0, y0 = row*cfg.size[0]-cfg.num_rows*cfg.size[0]/2, column*cfg.size[1]-cfg.num_cols*cfg.size[1]/2
    return row, column, tile.origin, tile.target_patches, geoms, surface_grid(geoms, x0, y0, *n)


def board_native(cfg, pitch, stones, stones_pitch=.025, workers=None, profile='exact'):
    """Yield (row, column, origin, target_patches, native_geoms, surface_grid) in tile_plan order."""
    workers = default_workers() if workers is None else workers
    jobs = [(cfg, entry, pitch, stones, stones_pitch, profile) for entry in tile_plan(cfg)]
    if workers <= 1 or len(jobs) <= 1:
        yield from map(_build_native, jobs)
        return
    import warp as wp
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context, initializer=_init_worker,
                             initargs=(wp.config.kernel_cache_dir,)) as pool:
        yield from pool.map(_build_native, jobs, chunksize=1)
