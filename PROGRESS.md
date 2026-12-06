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
