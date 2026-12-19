# Port notes

A summary of [dev_log/PORT.md](dev_log/PORT.md) (the original inventory) and
[dev_log/PROGRESS.md](dev_log/PROGRESS.md) (stage-by-stage evidence). Every difference
and its classification is in [parity.md](parity.md); test evidence is in
[validation.md](validation.md).

## Sources

| Alias | Repository | Revision |
|---|---|---|
| A | leggedrobotics/ame2_minimal (AME-2 source) | 34b6fe9 |
| M | mujocolab/mjlab | 898a700 |
| W | google-deepmind/mujoco_warp | 88b55fc |
| I | isaac-sim/IsaacLab (inherited helpers, test fixtures only) | a859a5f (2.3.2) |

Sources were read as committed Git blobs. Tests compare against them in memory
(`tests/source_fixtures.py`); no generated fixture is stored in the repository.

## What was ported (behaviour unchanged)

- **Task:** `Ame2-G1` goal reaching: 16 s episodes, policy dt 0.02 s (dt 0.005 s, decimation 4),
  one goal per episode sampled from terrain flat patches in a cone about world +x.
- **Observations:** `teacher_prop` (100), `teacher_mapping` (26×15×3 height scan with
  drift, invalid-ray fill and scheduled z noise), privileged critic vector (516).
- **Rewards:** all 23 active terms with source weights and constants, dt-scaled once;
  the component vector is captured before auto-reset and its sum equals the scalar reward.
- **Terminations:** timeout plus the four early guards (gravity, hip acceleration,
  illegal contact, stagnation).
- **Curricula:** terrain ladder with a success EMA, yaw-reset range, goal cone and
  map-noise schedules.
- **Randomization:** friction, torso mass/COM, actuator gains and armature, action delay
  of 0–1 physics substeps.
- **Networks:** AME-2 map encoder with 32-head attention over all 390 cells; soft-MoE
  critic with 16 experts and 23 value outputs (one per reward term).
- **PPO:** per-term GAE summed before one advantage normalization, clipped surrogate and
  value losses, value-loss renorm above 100, adaptive-KL learning rate, entropy decay,
  critic-only mirror augmentation.
- **Optimizer:** source hybrid Muon (matrices) / AdamW (vectors). The only change is that
  Newton-Schulz runs in fp32 instead of bf16 (the RTX 2080 Ti has no bf16).
- **Terrain:** all 12 active and 4 zero-weight families from the unchanged source
  generators, per-tile seeds, column allocation, row difficulty sampling and the
  flat-patch ring sampler.

## What had to change, and why

1. **Robot.** mjlab's nominal 29-DoF G1 is used instead of the source's 23-DoF asset:
   its actuators, gains, per-joint action scale and default pose. Observation, action
   and critic sizes grow (prop 82 → 100). Source checkpoints therefore do not load.
   Joint, body and contact selections are resolved by name, and the mirror maps are
   regenerated from the 29 joint axes.
2. **Simulator.** PhysX is replaced by MuJoCo-Warp, so contact impulses, friction
   combining and solver capacities are not identical. Task formulas and distributions are
   ported; trajectory parity is not claimed.
3. **Terrain representation.** The source meshes cannot run on the pinned MuJoCo-Warp:
   about 612k mesh pieces, flex triangles that crash the BVH rays, zero-thickness boxes.
   Every tile is therefore rebuilt natively from its unchanged source meshes, as boxes
   and heightfields. Stones are one exact box per stone (`--stones box`) to prevent
   tunnelling.
4. **Memory and contact limits.** A static collision pair table (`static_pairs.py`) and
   one shared terrain BVH for the height scan (`sensors/shared_rays.py`) are used. Both
   are bitwise equal to the default paths in tests. The geom–heightfield contact cap is
   raised from 50 to 384 because robots sank through fine heightfields. PPO minibatch
   gradients can be accumulated over chunks (exact; memory only).
5. **Resources.** The lab run uses 1024 envs on a 10×20 board instead of 4096 envs on
   10×60. The family distribution is unchanged; there are fewer column realizations.
   Curricula and entropy decay are scheduled per fraction of training
   (`resource_scaling.py`), because the source schedules assume 4096 envs × 5000 iterations.
6. **Run continuation.** `--continue-run` restores the LR scalar, entropy coefficient,
   schedule step counter, terrain levels, success EMA and RNG. A plain `--resume`
   keeps the source semantics, which restore optimizer state only.

## Additions that do not change learning

Logging and monitoring only: per-family diagnostics, a tunnelling detector checked
against the actual collision geometry, a contact-cap overflow stop rule, a CPU eval
watcher (goal filter, gait metrics, best-of-N videos), a supervisor that resumes after a
crash, and W&B errors that never stop training.
