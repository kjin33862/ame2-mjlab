# AME-2 + terrain-conditioned AMP (branch `amp`)

`--amp` adds one thing to the exact AME-2 port: the terrain-conditioned AMP style reward from the
CondAMP-H run. The env, its 23 reward terms and weights, observations, terminations (stagnation
included), curricula, PPO/Muon and the critic mirror are unchanged. The implementation is in
`src/ame2_mjlab/learning/cond_amp.py`, and its module docstring lists what was kept and what was
changed. There is no foothold penalty, AlphaNIST foothold or SGS.

## What is added

- **Reward.** One reward component, `amp_style = w * r_style * dt`, comes after the 23 AME-2
  components. `r_style = max(0, 1 - (D - 1)^2 / 4)` is in [0, 1]. The component is added to the
  scalar reward, and a 24th critic value head learns it.
- **Critic.** The 24-head critic copies every parameter of the 23-head critic. Only the new output
  rows are initialised fresh, under a forked RNG. So the actor, the 23 AME-2 heads and the global RNG
  stream start exactly as in the baseline.
- **Discriminator.** It is CondAMP-H's, with the AMPv2 schedule. It has a 10-group multi-hot
  condition, its own Adam at 1e-3, 20 steps per iteration of N·T/4 transitions and a 100k replay
  buffer. Its random draws come from its own generator.
- **Motion group.** CondAMP-H routed by the velocity command. AME-2 has no velocity command, so the
  group comes from the robot's measured pelvis velocity instead: heading frame, 0.5 s trailing mean,
  CondAMP-H thresholds. Expert windows are relabelled at load time with the same rule (the
  condamp-h-goal rule). Windows that are stored with a terrain group keep that group.
- **Standing only near the goal.** For policy samples, the standing group is allowed only when the
  goal is within 0.5 m (d_xy < 0.5, AME-2's stand-at-goal radius). Farther out, a sample that would be
  labelled standing is labelled slow_forward, so standing still away from the goal earns no easy
  standing-style reward (about 22 over the 5 s before stagnation, against a -10 stagnation penalty).
  Expert clips keep their labels.
- **Terrain group.** It comes from the env's board column:
  - `stair_up` → stairs_up
  - `stair_down` → stairs_down
  - `stones` and `gap` → gap
  - every other family adds no terrain group.
- **Data.** The data is `~/ref/amp_groups_kit32`, read only and never committed (override it with
  `--amp-data-dir` or `AME2_AMP_DATA_DIR`). It holds CondAMP-H's groups plus the 32 foot-locked KIT
  step_over_gap clips that pass the strict keep rule (IK error ≤ 5 mm, no joint-limit frame) and
  their mirrors: 186 clips in total.

  Minutes per group after relabelling:

  | Group | Minutes |
  |---|---:|
  | standing | 1.36 |
  | sideways | 0.57 |
  | backward | 1.19 |
  | slow_forward | 1.86 |
  | walk | 0.94 |
  | jog | 0.53 |
  | arc | 1.42 |
  | stairs_up | 1.76 |
  | stairs_down | 2.70 |
  | gap | 4.85 |
  | **Total** | **17.2** |

## Style weight

CondAMP-H paid `24 · r_task · r_style`, where `r_task` is the product of the two tracking kernels.
Inside that product, the style factor and the task factor each enter with coefficient 1, so its
style/task ratio is `mean r_style / mean r_task`. The ratios below are means over the training
log `~/train_d30_ampv2_product_ar025_condamp_h_1024.log`.

The AME-2 task rate `T` is the mean per-step value of position + heading + move2goal +
stand-at-goal, as weighted rates (`Σ wᵢ·rateᵢ`), measured from the previous exact run
`lab_muon_frac_c20_B512_20261208_171114` (+ `_resume4500`). Per iteration it is computed as
`Σ Episode_Reward · 16 s / (mean episode length · dt)`. That run covered iterations 1–10,256 of
its 20,000, so the CondAMP-H window below is the same fraction of its training: 0–51 %.

| Window | CondAMP-H `r_style` | CondAMP-H `r_task` | Ratio | AME-2 `T` (per s) |
|---|---:|---:|---:|---:|
| 0–51 % of training | 0.212 | 0.261 | **0.815** | **5.37** |
| Whole run | 0.226 | 0.295 | 0.766 | — |

The weight is fixed by `w · r_style / T = 0.815`, with CondAMP-H's own `r_style` (0.212) standing
in for ours. That gives `w = T / r_task = 5.37 / 0.261 = 20.6`, which is the default
`CondAmpCfg.style_weight`. At that weight the predicted style term is 4.4 per s against 5.37 per s
of task reward.

An alternative reading counts the product's weight 24 as task weight. That gives a ratio of 0.034
and `w ≈ 0.86`; it was not used.

## Tests

`tests/test_cond_amp.py` covers:

- the rules (thresholds, terrain columns, trailing mean = rollout average);
- the widened critic (same RNG, first 23 outputs equal);
- relabelling and sampling on synthetic clips;
- the local data folder (skipped without it);
- the weight-0 test: a full first iteration on a 2-env stair_up smoke board, with and without
  `--amp --amp-style-weight 0`. In that test:
  - every observation, the scalar reward and all 23 components are bitwise equal;
  - the style component is 0;
  - the global RNG after rollout + PPO update + discriminator update is equal.

## Unattended runs: tunnelling rule, checkpoints, supervisor (2026-12-11)

The first AMP run (`lab_exact_amp_B1024_it10k_20261210_211831`) stopped at iteration 1869 on the old
tunnelling count rule. That rule saw one resting right ankle at exactly 0.0500 m, counted five
times in one rollout.

**Tunnelling.**
- Every detection, one (env, body) at one step, goes to `tunnelling.csv` in the run directory. Each
  row has the iteration, step, env, body, tile family, column and level, depth, speed and vz, the
  geom, and whether it is the first detection of that (env, body, episode).
- The event count counts each (env, body, episode) at most once.
- Shallow detections (≤ 0.2 m) never stop the run.
- The run stops only if the same body of the same env is deeper than 0.2 m on two consecutive
  control steps of one episode (`diagnostics.TunnelStopRule`).
- The other stops are unchanged: NaN/inf, OOM, and contact-cap overflow.

**Checkpoints.** A checkpoint holds:
- the actor, the 24-head critic, the Muon/AdamW optimizer state, and the adaptive-LR and entropy
  scalars;
- the AMP discriminator, its Adam state, its normaliser, its generator and its replay buffer;
- the terrain levels, the success EMA, and the schedule step counter;
- the iteration;
- the torch, CUDA, numpy and Python RNG states.

`--continue-run` restores all of this. Checkpoints written before this change have no RNG,
generator or replay buffer; those start fresh, and the buffer refills in about 4 iterations.

On a stop rule or any exception except NaN/inf, the trainer writes `emergency_<it>.pt`. Its
`phase` records where the failure happened; `update` means the parameters may be partially
updated. On NaN/inf nothing is saved. Parameters are also checked for NaN/inf after every update.

**Retention** (`runner.prune_checkpoints`).
- Kept: every `model_<n>.pt` with n a multiple of 1000, the two most recent checkpoints, and every
  emergency checkpoint. Other regular checkpoints are deleted.
- Below 15 GB free, the oldest non-1000 checkpoints are deleted first, never the two most recent.

**Supervisor** (`scripts/supervisor.py`; header docstring).
- It resumes with `--continue-run` from the newest valid checkpoint (actor and critic finite).
- It uses an emergency checkpoint only if that checkpoint is newer, was not written mid-update, and
  the failure was not NaN/inf.
- After any early exit it waits 60 s and resumes, up to 4 restarts.
- If the same failure happens twice from the same checkpoint, the next start uses the checkpoint
  before it.
- It keeps the CPU eval watcher alive, with the same restart limit.
- It logs to `supervisor.log` in the run directory.

**Diagnostics only** (W&B `AMP/slow_forward_*` and `amp_slow_forward.csv`).
- The share of slow_forward samples whose 0.5 s mean horizontal pelvis speed is below 0.1 m/s
  (marching in place), their mean style score, and the mean style score of all slow_forward samples.
- The 0.5 s mean is the same measurement the routing uses.

## Options for the next run (2026-12-12; all off by default)

The defaults reproduce the running `lab_exact_amp_B1024_it10k` run. That run executes from the frozen
snapshot `~/ame2_runs/amp_4783dcd`, so these changes cannot reach it. Diagnosis behind them: stair_up
and stones success stayed at 0, with toe stubs at the first riser and feet into stone gaps. Hovering
earned about 5x as much style as trying (13.5/s style against about 5/s of AME-2 task terms).

| flag | effect | not AME-2? |
|---|---|---|
| `--amp-style-weight 4.0` | style weight (was 20.6) | AMP add-on |
| `--amp-style-gate progress` | `cond_amp.ProgressGate`: style is paid only if the episode's minimum goal distance fell by at least 0.02 m over the last 1.0 s, or the goal is within 0.5 m; otherwise 0. Reset at episode start and on a new goal. Discriminator training is unchanged. Logged as `AMP/gate_paid_share` and `AMP/ungated_style_reward`. | AMP add-on |
| `--amp-terrain-routing local` | `cond_amp.local_terrain_group` on the critic height scan (no drift). Reference = the lower of the two feet's ground heights; profile = highest hit within 0.12 m of the centre line. gap: a drop of at least 0.15 m (or no hit) that starts within 0.6 m ahead and is narrower than 0.6 m. Otherwise the first change of at least 4 cm within 0.6 m ahead gives stairs_up / stairs_down. Otherwise the mask has only the motion group. | AMP add-on |
| `--amp-drop-broken-stairs` | leaves out `cond_amp.BROKEN_STAIRS_UP_CLIPS` (3 clips + mirrors = 6 of 22 stairs_up clips) | AMP data |
| `--foot-clearance-weight -2.0` | `mdp/clearance.py`: AR025's one-sided `sum max(0, 0.10 - h) * \|v_xy\|`. h = foot site height above the highest critic-scan hit within 6 cm. Extra component `foot_clearance` with its own critic value head. | **changes AME-2's reward** |

Clearance weight: on the recorded stair_up / stones rollouts (AMP model_3500 and baseline model_10000),
the per-step cost has p99 0.25–0.26, so -2.0 gives a peak penalty of about 0.5/s. That is 10 % of
the AME-2 task terms' mean (about 5/s). Its episode mean is 0.07–0.12/s, at most 0.18/s. -2.0 is also
AR025's (mjlab's) weight.

Next run (component order: 23 AME-2 terms, `foot_clearance`, `amp_style`):

```bash
... ame2-train --profile lab --terrain-profile exact --stones box --amp --amp-style-weight 4.0 \
    --amp-style-gate progress --amp-terrain-routing local --amp-drop-broken-stairs \
    --foot-clearance-weight -2.0 ...
```
