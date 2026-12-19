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

## Stage 3 — Robot and sensor adapters

- Selected the external nominal mjlab G1 and mapped all 29 joints, actuator
  effort/velocity limits (including 5020 waist/ankle families), default pose,
  root height, masses, aliases and per-joint action scales.
- Added raw clipping before the robot transform, inclusive reset-time delay
  0..1 with processed-action history seeded on reset and advanced per physics
  application; all-link four-sample contacts/timers and ten separate pair
  sensors (eight torso/arm pairs); source history transpose and pair-norm sum.
- Added ij/yx scan rays, world-frame per-env drift, separate body/drift versus
  20 m launch reference, invalid-ray fill, xyz mapping noise; added lazy FD
  acceleration with elapsed time and two-update reset blanking.
- Tests: `OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ame2-mpl .venv/bin/python -m
  unittest discover -s tests -p test_adapters.py -v` — 7 CPU tests passed.
  Included pinned mjlab ray preparation with yaw/drift and repeated updates,
  source-grid association on a sloped surface, clipping versus scaling,
  subset resets, non-cancelling pair aggregation and exact nominal manifest.
- Open issues: actual simulator sensor wiring, scan freshness at reward time,
  applied torque mapping and a bounded reset/step smoke remain for assembly.
  No GPU computation or training has run.

## Stage 4 — Goal MDP

- Implemented all 23 ordered reward rates with exact source constants/weights,
  five termination guards, goal cone sampler/pose command, teacher prop/critic
  groups, reset distributions, startup model-field randomization, three source
  schedules, persistent terrain EMA and name/axis-based critic reflection.
- Persisted body selections, reward ordering and merged head/contour aliases.
  Reconciled source COM velocities, link positions and COM reset writes.
  Documented the effective MuJoCo friction/priority rule in docs/parity.md.
- Tests: `OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ame2-mpl .venv/bin/python -m
  unittest discover -s tests -p test_mdp.py -v` — 11 CPU tests passed. Compared
  all 23 rates and five termination outputs to committed A functions on synthetic
  state; checked weights/order against A config, goal observation outputs,
  snapshot stagnation, hip/foot pairing, schedules, cone probabilities/fallback,
  EMA persistence, reset/default-zero wrists, startup field subsets and reflection.
  Exercised the pinned mjlab reset method to prove ending-goal curriculum runs
  before command resampling and episode-counter reset.
- Open issues: actual scene state/force extraction, reward-buffer capture and
  sensor freshness remain for task assembly. Simulator friction/merged-body
  differences are explicit; no trajectory parity is claimed. No training run.

## Stage 5 — Networks

- Copied the teacher AME-2 encoder/attention and dense soft-MoE tensor math;
  adapted dimensions to prop 100, map 26x15x3, action 29, critic input 516,
  16 experts and 23 reward outputs. Learned log std starts at zero (std 1).
  Added an explicit fp32 factory; normalization remains a no-op.
- Kept all 390 cells before 32-head attention. Parameter counts: actor
  1,280,058; critic 9,162,112. Teacher TorchScript twin exports deterministic
  means; corrected upstream wrapper's nonexistent method call on Normal.
- Tests: `OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ame2-mpl .venv/bin/python -m
  unittest discover -s tests -p test_models.py -v` — 3 CPU tests passed:
  real-shape forward/backward with finite gradients, exact actor/critic/attention
  outputs after weight transfer against committed source, Gaussian shape/std/KL,
  no normalization, full attention grid, TorchScript after sampling. ONNX remains
  explicitly unsupported. No checkpoint or model artifact committed.
- Open issues: PPO/rollout integration is next; GPU allocation/throughput remains
  unmeasured and belongs to stage 8. No training or GPU computation has run.

## Stage 6 — PPO integration

- Added local teacher rollout storage/PPO/runner: [T,N,23] rewards, values and
  returns; summed single policy advantage normalized once with sample std;
  cloned weighted/dt-scaled reward bridge with scalar-sum assertion and source
  timeout bootstrap. Kept the source epoch/minibatch permutation behavior.
- Implemented critic-only original+mirror augmentation, clipped surrogate/value
  losses, gradient renorm above 100, separate actor/critic norm-1 clipping,
  adaptive KL LR boundaries, entropy decay once per update, Adam and fp32.
- Added checkpoint guards for ordered rewards, joint/body/contact ordering,
  source hashes and optimizer/precision. Save/load preserves completed update,
  entropy, adaptive LR, optimizer and RNG; teacher export carries metadata.
- Tests: `OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ame2-mpl .venv/bin/python -m
  unittest discover -s tests -p test_ppo.py -v` — 5 CPU tests passed. GAE and
  combined normalization match committed source exactly; tested timeout clone
  and scalar bridge, value-loss gradient renorm, KL boundaries, actor versus
  doubled critic batches, entropy cadence/floor, metadata rejection and exact
  parameter continuity on the next synthetic update after checkpoint resume.
- Open issues: task reward-buffer capture before auto-reset and actual CLI/
  environment integration remain for stage 7. Resume restores learning state;
  it does not claim exact simulator trajectory replay. Synthetic CPU updates
  were unit tests, not environment training. No GPU computation has run.

## Stage 7 — Task assembly and CLI

- Registered Ame2-G1/Ame2-G1-Lab and source play; added local train/play entry
  points for the custom scene. Source is 4096 envs/5000 updates; lab is 1024
  envs/10000 updates, with env count explicitly PROVISIONAL. Tests assert that
  these are the only profile differences. Adam/fp32 and the full 10x60 board
  remain in both. Added per-family curriculum metric logging and lab handoff docs.
- Completed stage 2's deferred simulator collision importer: split convex pieces,
  proved volume-preserving decomposition of closed nonconvex pieces, and exact
  radius-zero static triangles for open heightfields. Preserved gaps, vertical
  faces and empty space below source surfaces; no hull or spawn-target fallback.
- Wired all-body/pair physical forces, source force-based contact timers, current
  reward-time rays, COM reset writes and cloned 23-component rewards before
  auto-reset. Added nonfinite/capacity checks. Static-flex backend compatibility
  uses direct teacher sensors and skips only guarded zero passive spring terms;
  no installed dependency code is patched. Details and limitations: docs/parity.md.
- Pinned Warp 1.12.0 (the backend's declared minimum) after 1.20.0 failed backend
  code generation. The primitive CPU backend step and both terrain paths pass.
  MuJoCo remains 3.11.0; simulator Git pins are unchanged. All dependencies remain
  confined to the repository .venv. Updated actual source/license mappings.
- Tests: `OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ame2-mpl .venv/bin/python -m
  unittest discover -s tests -v` — all 48 CPU tests passed, no skips, in 18.368 s.
  Assembly includes real closed/open terrain reset/steps, contacts/torques,
  timeout capture, profile/registry checks and curriculum metric logging;
  collision tests include native MuJoCo surface contacts and force decoding.
  CLI smoke: 1 env, climb_up .55 fixture, 3 policy steps with real model inference,
  8.443 s, observations [1,100]/[1,26,15,3]/[1,516], 23 heads, zero training
  updates. This was CPU; VRAM is not applicable. No training or memory sweep ran.
- Open issues: this execution environment exposes no CUDA device. Full 600-tile
  runtime allocation, CUDA adapter correctness/capacities, throughput and 11 GB
  fit are unmeasured. Stage 8 needs the lab 2080 Ti, a bounded full-board probe
  harness including T=24 rollout and PPO backward allocation, then a measured
  env-count decision before launch. See docs/validation.md and docs/lab_run.md.

## Stage 8 — GPU validation (partial; blocked on terrain import)

- Lab machine: RTX 2080 Ti 11 GB, driver 580.95.05, torch 2.9.1+cu128, warp 1.12.0,
  mujoco 3.11.0, mujoco-warp 3.8.0.2, mjlab 1.4.0 (`uv sync --frozen`, repo .venv only).
- CPU suite: 48 run, 46 passed, 2 skipped (both need <IsaacLab checkout>, absent on the lab
  machine; skips are not passes). One-tile GPU smoke (`--smoke`, climb_up .55) passed.
- The full 10x60 board cannot be built or run with the stage-7 importer:
  - three climb_up tiles fail the kernel-point proof (row, col, difficulty, seed):
    (8, 20, .823, 1452716429), (9, 22, .978, 2549844792), (8, 23, .880, 2223531162);
  - all 30 stair_up tiles fail MuJoCo compilation: the centre platform is a
    zero-thickness box (`tot_height - num_steps*step_height = 0`), whose mesh hull
    MuJoCo rejects (`coplanar vertices`);
  - about 612k named collision pieces make MjSpec assembly quadratic (about 10+ hours);
  - triangle flexes (2.58M triangles) crash the pinned backend's BVH rays
    (`_ray_bvh` per-world stride excludes flex entries: CUDA error 700), have no
    broadphase, and cost about 267 B per triangle per env. Details and measurements:
    the stage 8 report (not in the repository). A native rebuild of the terrain is under review.
- Added an ordered parallel tile build (`terrains/parallel.py`): tiles are generated
  and their collision import planned in spawned, nice-10, single-threaded workers;
  the parent applies plans to the MjSpec in tile_plan order. AME2_TERRAIN_WORKERS
  selects the count (0/1 = serial). Per-tile seeds and generator code are unchanged.
- Identity evidence (`scripts/tile_identity.py`): the previous commit's serial code
  (one process, plan order) and the parallel path (plans pickled across processes)
  were digested per tile: spec contents (mesh vertices/faces, geom attributes, flex
  data), compiled model arrays and names, spawn origin and target patches. All 600
  records are identical: 567 compile, 30 stair_up raise the same compile error in both
  (spec digests still identical), and the three climb_up tiles above raise the same
  importer error in both. Building every tile took 1276 s serially vs 102 s in parallel.
- Added `scripts/lab_probe.py` (bounded terrain/learning probes with peak process VRAM,
  timings and GPU checks). It requires a buildable board and has not yet run on GPU.
- CPU suite after the refactor: 48 run, 46 passed, 2 skipped. No training ran.

## Stage 8 (continued) — native terrain, 1024-env probe

- Native terrain (`terrains/native.py`, default `collision="native"`): every tile is rebuilt
  from its unchanged source meshes (boxes, hfield caps, hfields). The full board builds in
  about 19 s: 9,174 geoms, 1,130 hfields, no flexes. All 600 tiles convert, including the
  three climb_up tiles and the 30 stair_up tiles the stage-7 importer could not build.
  Representations, pitches, memory and measured errors: docs/parity.md.
- Stones are one hfield per tile at 0.025 m, because the pinned `put_model` enumerates all
  geom pairs unconditionally. The heightfield families use 0.05 m (the finest pitch within
  the ≈ 3 GB terrain budget). The stones gap gate passes at 0.025 m: worst narrowing
  0.85 cm, 0 gaps closed (8,313 pairs, hardest level).
- Simulator settings: NXN broadphase with the AABB filter (identical contact set on the
  same state; collision about 7× faster). Seam overlaps of 0.1 mm for hfields and boxes
  (0 seam-ray misses on 298k rays).
- PPO: optional exact gradient accumulation (`--micro-batches`; same gradients, tested).
  `torch.cuda.empty_cache()` after each update; W&B scalar logging (`--wandb-project`).
- Tests: CPU suite 57 run, 55 passed, 2 skipped (IsaacLab absent). Added test_native.py and
  the micro-batch equivalence tests.
- GPU, 1024 envs, `--micro-batches 4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`:
  - peak process VRAM 10,294 MiB;
  - 15.9 s per iteration (rollout 3.9 s, update 11.9 s), projecting 44.1 h for 10k iterations;
  - finite values, 23-term sums, capacity (≤ 232 of 2,048 constraints per env) and checkpoint
    round trip all pass. With 1–2 micro-batches the update runs out of memory.
- **Blocking:** 44 of 18,000 source target patches (35 stones, 9 obstacles) fail the source
  flatness rule on the native surface. In each, one ring point lies within one hfield pitch
  of a 0.3–3 m vertical step. Resolving this changes goals, so it awaits a decision.
  No training has been launched.

- Decisions before launch: source target patches kept unchanged (option A; the 44 failures
  are recorded as measured terrain error in parity.md). Lab save interval set to 500
  (resource only; the profile test now authorizes env count, update count and save
  interval as the only differences from source).

- First lab run (2026-12-06 18:54, PID 2384598) stopped by decision after about 180 iterations:
  MuJoCo-Warp's 50-contact geom–hfield cap made falling robots sink through the 0.025 m stones
  hfield (joint-limit and value-loss spikes). It also printed 60M warning lines (4.9 GB of log),
  which would have filled the disk in about 11 h. Fix: runtime cap 384
  (`ame2_mjlab.hfield_contacts`, docs/parity.md); `scripts/launch_lab.sh` filters and counts
  overflow lines. Probe at cap 384: 0 overflow, 16.32 s/iteration (≈ 45.3 h), peak 9.6–10.5 GiB.
