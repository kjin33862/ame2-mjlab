# Terrain profiles

`--terrain-profile exact|lite` (train, `scripts/eval_watcher.py`, `PROFILE=` for
`scripts/launch_lab.sh`) selects how the AME-2 board is **built** as MuJoCo collision
geometry. Nothing else differs: encoder, critic, rewards, terminations, curricula,
observations, PPO/Muon, mirror and schedules are the same code with the same settings.
Full measurements and history are in [dev_log/TERRAIN_LITE.md](dev_log/TERRAIN_LITE.md).

## exact (default)

The native board: boxes and heightfields rebuilt from the unchanged source meshes
([parity.md](parity.md)). With `--stones box` every stone is one exact box, and gaps are
open void, as in the source. `tests/test_terrain_profile.py` hashes the compiled geometry,
goal patches and spawn origins against golden hashes. The full 10×20 lab board is checked
with `AME2_FULL_BOARD_TESTS=1`.

## lite (optional approximation)

The same board, with one change: every stones field is one heightfield per tile.

- Sub-terrain families, proportions, difficulty sampling, per-tile seeds, spawn origins
  and goal patches are identical (hashed). Every non-stones tile is identical to exact.
- Stones are a 0.025 m heightfield. Stone tops are exact at the vertices, and sides become
  ramps one pitch wide. Edges are edge-centred: within ±1.25 cm of the source edge, with a
  guard so that no open source gap closes along a triangle edge.
- Gaps and sunk stones end in a pit 0.30 m below the walking surface, instead of open void
  or a floor 0.65–1.5 m down. No termination is changed.
- Why: on the 10×20 board, stone boxes are 89 % of all terrain geoms (19,914 of 22,385),
  and with them 89 % of the per-world geom memory and robot–terrain broadphase pairs.
  Lite has 3,096 geoms.

Run names for lite must contain `lite`. The profile is recorded in `run_metadata.json`
and the W&B config.

## GPU probes (RTX 2080 Ti, 10×20 board, untrained policy)

| Profile | Envs (micro-batches) | Iterations | Peak process VRAM | s/iteration (rollout + update) |
|---|---|---:|---|---|
| exact, `--stones box` | 1024 (8) | 10 | 7.34 GB | 18.9 (6.4 + 12.4) |
| lite | 1024 (8) | 50 | 6.40 GB | 16.3 (3.9 + 12.4) |

Neither probe had a contact-cap overflow. Lite's single tunnelling event was 5.4 cm deep;
the exact probe had none. These are short probes: rollout time changes as episodes
get longer during training.

## Known differences of lite

- A foot that misses a stone lands on the pit floor 0.30 m down, not in a deep void.
- Stone sides are 0.025 m ramps, and contacts on a stone edge differ by up to 1.25 cm.
- Goal patches are identical. Of the discs that are flat on exact, 99.5 % or more stay
  flat on lite (tested); all 1,754 did on the measured board.
