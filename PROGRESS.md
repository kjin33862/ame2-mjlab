# Port progress

## Stage 1 — Freeze API and inherited behavior

- Froze dependencies in uv.lock; installed only into .venv. Selected Adam/fp32.
  MuJoCo remains 3.11.0, including the loaded C library. Fixed fresh-resolution
  viewer overlap by pinning mjviser 0.0.14; removed mujoco-core 4.1.0. Recorded
  the existing mujoco-warp 3.8.0.2 metadata override without changing its Git pin.
- Audited inherited Isaac commands, ray references/order, flat-patch rejection,
  terrain allocation/rollover, COM/link conventions and mass/inertia reset.
  Added parity notes, license attribution and a reproducible nominal model
  manifest: 29 joints, 30 bodies, 25 critic contact bodies; critic dimension 516.
- Tests: `MPLCONFIGDIR=/tmp/ame2-mpl .venv/bin/python -m unittest discover -s tests
  -p test_api.py -v` — 2 CPU tests passed, including fresh model compilation,
  manifest equality, gains/action scales and simulator version checks.
- Open issues: GPU compatibility of the recorded simulator Git/version pair
  still needs the stage 7 bounded smoke. No GPU test or training has run.
  The supplemental Isaac revision is the fixture contract, not a claim about
  the exact unpinned runtime used by upstream.

## Stage 2 — Terrain geometry and targets

- Ported all 12 active and four zero-weight source families, preserving mesh
  vertices/faces, disconnected pieces, steep-edge heightfield quantization,
  holes, perturbed tops and returned spawn origins. Added source 60-column
  assignment, all 600 row/column realizations, sampled row difficulty and
  environment-column allocation. Kept 12 m tiles and the 10 m border config.
- Added CPU Warp mesh rays and the inherited ring rejection sampler. Patches
  are sampled before board translation, stored in memory and placed with the
  source origin; missing target output never falls back to spawn.
- Tests: 4 `test_terrain.py` tests and 4 `test_flat_patches.py` tests passed on
  CPU with `OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ame2-mpl .venv/bin/python -m
  unittest discover -s tests -p '<file>' -v`. Compared geometry to live committed
  source fixtures for 40 family/difficulty cases; checked patch validity for
  those same cases, tilted surfaces, misses, sample distribution, and exact
  source rejection output on a mesh with a hole. No generated data committed.
- Open issues: collision import/decomposition and whole-board mjlab assembly
  remain for stage 7; these geometry tests do not claim MuJoCo contact parity.
  CUDA was unavailable inside the sandbox; all stage 2 computation used CPU.
