"""Stones-as-hfield gate: free gap between neighbouring stones, source vs native hfield.

For every stones tile at the hardest level (row 9), every pair of neighbouring stones
(facing across a gap of <= 0.4 m with >= 0.1 m overlap; sunk stones excluded) is profiled
at 0.5 mm on the perpendicular line through the middle of the overlap, for the source
stone surface and the native stones hfield (evaluated analytically with MuJoCo's cell
diagonal). The free gap is measured at the lower stone's top height (minus 1 mm) and
2, 5, 10 cm below it. Narrowing = source free width - native free width (positive =
native gap is narrower).

  .venv/bin/python scripts/tools/stones_gap_check.py [pitch ...]
"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing
import sys

import numpy as np

DEPTHS = (.001, .02, .05, .10)
MIN_TOP_WIDTH = .15        # a stone top run must be at least this long (stones are >= 0.41 - 2*0.12 wide)
TOP_BAND = (-.35, .45)     # normal stone tops: +-box_height + flat_rise; excludes sunk (-1.5) / raised (+1.5) stones


def hfield_height(g, x, y):
    """MuJoCo hfield surface (diagonal (i,j)-(i+1,j+1)) from NativeGeom data (rows +y first)."""
    Z = g.data[::-1].T*g.size[2]+g.pos[2]           # [nx, ny], i along x
    nx, ny = Z.shape
    p = 2*g.size[0]/(nx-1)
    x0, y0 = g.pos[0]-g.size[0], g.pos[1]-g.size[1]
    u, v = (x-x0)/p, (y-y0)/p
    i = np.clip(np.floor(u).astype(int), 0, nx-2); j = np.clip(np.floor(v).astype(int), 0, ny-2)
    fx, fy = u-i, v-j
    z00, z10, z01, z11 = Z[i, j], Z[i+1, j], Z[i, j+1], Z[i+1, j+1]
    return np.where(fx >= fy, z00+fx*(z10-z00)+fy*(z11-z10), z00+fy*(z01-z00)+fx*(z11-z01))


def runs(mask):
    """(start, end) index pairs of True runs."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def gaps(s, hs, hn, where):
    """Gaps between consecutive stone tops along one profile.

    A stone top is a run >= MIN_TOP_WIDTH where the source surface is within the
    normal stone-top band (raised/sunk stones and floors are outside it). A gap is
    accepted only if the source surface between two tops lies below both tops.
    """
    out = []
    band = np.isfinite(hs) & (hs > TOP_BAND[0]) & (hs < TOP_BAND[1])
    tops = [(a, b) for a, b in runs(band) if s[b-1]-s[a] >= MIN_TOP_WIDTH]
    for (a1, b1), (a2, b2) in zip(tops, tops[1:]):
        z1, z2 = np.median(hs[a1:b1]), np.median(hs[a2:b2])
        between = hs[b1:a2]
        zmin = min(z1, z2)
        if len(between) == 0 or not np.all(~np.isfinite(between) | (between < zmin-.002)):
            continue
        c = (b1+a2)//2
        seg = slice(max(a1, c-400), min(b2, c+400))
        cc = c-seg.start
        row = dict(source_gap_at_top=float(s[a2]-s[b1-1]), where=[*where, float(s[c])])
        for depth in DEPTHS:
            h = zmin-depth
            free_s = (~np.isfinite(hs[seg])) | (hs[seg] < h)
            free_n = hn[seg] < h
            def width(free):
                if not free[cc]:
                    return 0.
                a = cc
                while a > 0 and free[a-1]: a -= 1
                b = cc
                while b < len(free)-1 and free[b+1]: b += 1
                return float(s[seg][b]-s[seg][a])
            row[f'narrowing_{int(depth*1000)}mm'] = width(free_s)-width(free_n)
        out.append(row)
    return out


def stone_tops(stones):
    """Top rectangle and height of every stone (axis-aligned tops; xy shift does not rotate)."""
    tops = []
    for c in stones.split(only_watertight=False):
        V = np.asarray(c.vertices)
        t = V[np.argsort(V[:, 2])[4:]]
        tops.append((t[:, 0].min(), t[:, 0].max(), t[:, 1].min(), t[:, 1].max(), t[:, 2].max()))
    return np.array(tops)


def neighbour_pairs(tops, max_gap=.4, min_overlap=.1):
    """(i, j, axis, line_coord, s_from, s_to): stones facing each other across a gap along `axis`."""
    pairs = []
    for i in range(len(tops)):
        for j in range(len(tops)):
            if i == j:
                continue
            for axis in (0, 1):
                a0, a1 = (0, 1) if axis == 0 else (2, 3)          # along-axis extent
                b0, b1 = (2, 3) if axis == 0 else (0, 1)          # cross extent
                gap = tops[j, a0]-tops[i, a1]
                ov0, ov1 = max(tops[i, b0], tops[j, b0]), min(tops[i, b1], tops[j, b1])
                if 0 < gap <= max_gap and ov1-ov0 >= min_overlap:
                    pairs.append((i, j, axis, (ov0+ov1)/2, (tops[i, a0]+tops[i, a1])/2, (tops[j, a0]+tops[j, a1])/2))
    return pairs


def free_width(s, free, centre):
    c = int(np.argmin(abs(s-centre)))
    if not free[c]:
        return 0.
    a = c
    while a > 0 and free[a-1]: a -= 1
    b = c
    while b < len(free)-1 and free[b+1]: b += 1
    return float(s[b]-s[a])


def tile_job(args):
    cfg, entry, pitches = args
    import trimesh
    from ame2_mjlab.terrains.allocation import generate_tile
    from ame2_mjlab.terrains.flat_patches import MeshRaycaster
    from ame2_mjlab.terrains import native
    row, column, family, difficulty, seed = entry
    tile = generate_tile(cfg, family, difficulty, seed, row, column, sample_patches=False)
    stones = next(m for m in tile.meshes if m.is_watertight and native._is_stone_field(m))
    ray = MeshRaycaster(stones)
    tops = stone_tops(stones)
    sunk = tops[:, 4] < -1.
    pairs = [p for p in neighbour_pairs(tops) if not (sunk[p[0]] or sunk[p[1]])]
    geoms = {pitch: native._stones_hfield(stones, pitch)[0] for pitch in pitches}
    result = {pitch: [] for pitch in pitches}
    for i, j, axis, line, s0, s1 in pairs:
        s = np.arange(s0, s1, .0005)
        xy = np.stack([s, np.full_like(s, line)], 1) if axis == 0 else np.stack([np.full_like(s, line), s], 1)
        hs = ray.heights(xy).astype(float)
        gap_top = float(tops[j, 0 if axis == 0 else 2]-tops[i, 1 if axis == 0 else 3])
        centre = (tops[i, 1 if axis == 0 else 3]+tops[j, 0 if axis == 0 else 2])/2
        zmin = min(tops[i, 4], tops[j, 4])
        raised = bool(max(tops[i, 4], tops[j, 4]) > 1.)
        for pitch, g in geoms.items():
            hn = hfield_height(g, xy[:, 0], xy[:, 1])
            r = dict(source_gap_at_top=gap_top, raised_neighbour=raised, where=[row, column, axis, float(line), float(centre)])
            for depth in DEPTHS:
                h = zmin-depth
                ws = free_width(s, ~np.isfinite(hs) | (hs < h), centre)
                wn = free_width(s, hn < h, centre)
                r[f'narrowing_{int(depth*1000)}mm'] = ws-wn
                r[f'source_width_{int(depth*1000)}mm'] = ws
            result[pitch].append(r)
    return row, column, difficulty, result


def _init():
    import os
    os.nice(10)


def main():
    pitches = [float(p) for p in sys.argv[1:]] or [.025, .05]
    from ame2_mjlab.terrains.config import AME2_TERRAINS_CFG_G1
    from ame2_mjlab.terrains.allocation import tile_plan
    cfg = deepcopy(AME2_TERRAINS_CFG_G1)
    jobs = [(cfg, e, pitches) for e in tile_plan(cfg) if e[2] == 'stones' and e[0] == cfg.num_rows-1]
    with ProcessPoolExecutor(16, mp_context=multiprocessing.get_context('spawn'), initializer=_init) as pool:
        results = list(pool.map(tile_job, jobs))
    summary = {}
    for pitch in pitches:
        rows = [r for *_, res in results for r in res[pitch]]
        summary[pitch] = dict(gaps=len(rows), source_gap_mean=float(np.mean([r['source_gap_at_top'] for r in rows])),
                              source_gap_min=float(np.min([r['source_gap_at_top'] for r in rows])))
        for depth in DEPTHS:
            k = f'narrowing_{int(depth*1000)}mm'
            v = np.array([r[k] for r in rows])
            summary[pitch][k] = dict(worst=float(v.max()), mean=float(v.mean()), p99=float(np.percentile(v, 99)),
                                     closed=int(sum(1 for r in rows if r[k] >= r['source_gap_at_top']-1e-3)),
                                     worst_examples=[dict(narrowing=float(v[i]), **rows[i]) for i in np.argsort(-v)[:3]])
    out = dict(tiles=[(r, c, d) for r, c, d, _ in results], summary=summary)
    from pathlib import Path
    Path('logs/stage8').mkdir(parents=True, exist_ok=True)
    Path('logs/stage8/stones_gap_check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
