# Validation through task assembly

The stages are recorded individually in dev_log/PROGRESS.md. Tests use committed A/I
source blobs read-only and construct synthetic fixtures in memory; no generated
data, fixtures, checkpoints or logs are tracked.

The CPU suite covers dependency/library pins and actual model manifests;
40 source terrain family/difficulty cases; column allocation and patch rejection;
29-joint transforms, substep delay, ray association/drift, pair histories and FD
reset cadence; all 23 rewards/five terminations against source functions;
curriculum reset order, reflection, fresh seeded initialization equality (every
actor/critic parameter and per-layer std), weight-transfer equality and backward;
GAE, timeout bootstraps, loss gradients, KL limits and source checkpoint-load semantics. Hybrid Muon/AdamW is the
default in fp32; Adam is a non-default experiment.

Assembly checks include source/lab profile equality except the environment
count, registry/play config loading, real one-env reset/steps,
physical contact/torque mapping, clean critic observations, timeout reward-vector
capture before reset, native collider checks on perturbed tops and gaps, and
radius-zero static heightfield triangles including vertical faces and empty
space beneath the surface. The triangle contact-force decoder is checked against
native CPU MuJoCo. Separate rough and climb-up geometry fixtures exercise both
collision paths.

The command used for the complete suite is:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ame2-mpl .venv/bin/python -m unittest discover -s tests -v
```

Final stage 7 result: **48 tests passed, no skips, in 18.368 seconds** on CPU.
The CLI smoke used one climb_up tile at difficulty .55, one environment and three
policy steps with actual actor/critic inference in 8.443 seconds; zero training
updates. It returned prop [1,100], mapping [1,26,15,3], critic [1,516] and 23 reward
heads. This fixture is explicitly smaller than either training profile.

Reference-specific tests require the pinned A/I Git objects in read-only
checkouts given by `AME2_MINIMAL_DIR` and `ISAACLAB_DIR` (default: sibling folders
of the repository; `tests/source_fixtures.py`); when absent they report skips, not parity success.
Other tests remain runnable without those checkouts.

This execution environment exposes CPU only. GPU VRAM/timing is unmeasured.
CPU fixtures prove neither full-board allocation nor 1024/4096-env feasibility.
No learning curve, successful goal-reaching policy, PhysX trajectory parity or
11 GB fit is claimed. The full 600-tile scene, static triangle state, convex
pieces, randomization fields, ray contexts and PPO activations all need a lab
memory measurement. The smoke fixture is never substituted into either registered
training profile.

Backend differences and compatibility guards are explicit in parity.md. Geometry
ray comparisons use fp32 launch-height tolerances; native collider/triangle tests
also check actual collision surfaces, avoiding a ray-only fidelity claim. No
unverified hull or spawn-target fallback is accepted. GPU behavior of these
adapters and long-horizon stability remain stage 8 work.


Muon optimizer validation compares multi-step synthetic parameter/state updates to
the pinned source optimizer with its single bf16 working cast replaced by fp32.
It covers tall/wide/conv/vector/scalar parameters, missing gradients, nonzero
weight decay and non-Nesterov configuration. Both groups' adaptive-KL LRs are
checked in full and chunked PPO paths. Checkpoint tests serialize/restore model
and optimizer state and reject optimizer types in both directions. Source load
does not restore the scheduler scalar, entropy coefficient or RNG; tests now
preserve those source semantics. Micro-batch tests also compare final CPU RNG
state and pre-step gradients (3 and 16 requested chunks, with/without renorm).

All historical GPU measurements in parity.md/lab_run.md used Adam and do not
validate Muon. No GPU commands, memory probes or training were run for this task.

Muon audit result (2026-12-07, laptop, CUDA_VISIBLE_DEVICES=''):
**72 tests passed, no skips, in 63.996 seconds** with the complete command above.
The subsequently strengthened serialized optimizer-state/identical-next-step
check passed with all three focused Muon tests (0.196 seconds).
`git diff --check` and `bash -n scripts/launch_lab.sh` also passed.
`uv sync --frozen` completed without lock/dependency changes; MuJoCo remains 3.11.0.

## AME-2-only cleanup (2026-12-18, CPU)

- Full suite with `AME2_FULL_BOARD_TESTS=1`: **104 tests, OK, 2 skipped** (both need an
  IsaacLab checkout). The exact-board identity tests pass, including the full 10×20 lab
  board hash (`test_full_lab_board_matches_muon`).
- Equivalence with the pre-cleanup code, with all optional extensions
  off: fixed seed, 8 envs, one `TeacherRunner.learn(1)` with 50 rollout steps and one PPO
  update. Recorded: every step's observations, actions, scalar rewards, all 23 reward
  components, dones and the torch RNG state, plus the actor, critic and optimizer state
  and the torch / NumPy / Python RNG after the update. All are **bitwise equal**, both on
  the stair_up smoke fixture and on the 10×20 exact board with `--stones box`.
