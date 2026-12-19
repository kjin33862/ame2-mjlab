# AME-2 G1 teacher port inventory

## Contract and evidence

This is a planning and package-skeleton commit only. There is no environment,
model, PPO, or training implementation yet. Target: `Ame2-G1` goal-reaching
teacher, with mjlab's 29-joint G1, nominal actuators/gains, per-joint action scale,
and default pose. No AMP, discriminator, imitation objective, motion data, or
student pipeline. Training belongs on the lab RTX 2080 Ti (11 GB), later.

Sources were inspected as committed Git blobs, not by changing checkouts:

- **A**: `<ame2_minimal checkout>` at
  `34b6fe9eae6ff2c599ca6ecffa24c76e9bce8148`; HEAD matches the requested commit.
- **S**: `<private reference checkout>`, `<private reference branch>` at
  `aa8f1c8b6e421de6a094f26948d5ba1a6187586f`. All branch source reads used
  `git -C <private reference checkout> show <private reference branch>:<path>`.
- **M**: mjlab at `898a700514f8d3c92146ec158190e6f2e4d8c11a`, inspected via
  `git show` against the available `<mjlab checkout>` object database. This is the exact
  revision in **S** `uv.lock:953-955`, not the current mjlab release or checkout.
- **I** (supplemental): `<IsaacLab checkout>` at
  `a859a5f9d29c3afcfe05f77735e3aaf167c0894e`, VERSION2.3.2. A
  `README.md:28` names Isaac Lab2.3.2; its exact runtime commit is not pinned.
  The six inherited files inspected below were checked against I HEAD. I paths
  below are relative to `source/isaaclab/isaaclab/`.
- The supplied port plan **does not exist** at audit time. Its
  inventory could not be verified; the inventory below was built from source.
- A working-tree status command on A encountered its Git LFS clean filter trying
  to create a temporary file in the read-only reference. It failed. Subsequent
  reference inspection used `git show`/`ls-tree` only, which avoids that filter.

Reference notation below is `A path:line-range`, `S path:line-range`, `I path:line-range`, or
`M path:line-range`; all paths are relative to those repositories and line numbers
refer to the revisions above. For compactness:

| Alias | Full path in A |
| --- | --- |
| E | `ame2/ame2/tasks/ame2_env_cfg.py` |
| C | `ame2/ame2/tasks/agents/rsl_rl_ppo_cfg.py` |
| T | `ame2/ame2/tasks/terrains.py` |
| G | `ame2/ame2/tasks/custom_terrains.py` |
| O | `ame2/ame2/tasks/mdp/observations.py` |
| R | `ame2/ame2/tasks/mdp/rewards.py` |
| D | `ame2/ame2/tasks/mdp/terminations.py` |
| U | `ame2/ame2/tasks/mdp/curriculums.py` |
| V | `ame2/ame2/tasks/mdp/events.py` |
| P | `rsl_rl/rsl_rl/algorithms/ppo.py` |
| N | `rsl_rl/rsl_rl/models/AME2_models.py` |

Statuses: **copy as is** means preserve the pure tensor/numerical operation;
packaging imports and attribution still need adjustment. **Adapt** means preserve
behavior with the concrete API/robot changes listed. **Not possible in mjlab**
means exact simulator equivalence is unavailable; it does not mean omit the task
term. Excluded items are identified separately rather than called impossible.

## Task, simulation, actions, sensors

| Item and verified source | Disposition and target behavior |
| --- | --- |
| Registration: A `ame2/ame2/tasks/__init__.py:18-26` maps `Ame2-G1` to `Ame2EnvCfg_G1` and `PPORunnerCfg` | **Adapt** Gym/Isaac registration to mjlab task registry and the `mjlab.tasks` package entry point, only when implementation exists. Do not register an empty task now. |
| Scene/timing: A E:47-65,659-687 | **Adapt** generated terrain, 4096 source envs, spacing 2.5 m, initial levels 0..5, dt 0.005 s, decimation 4, policy dt 0.02 s, 16 s / 800-step episodes. Keep timing and horizon. Env count will be an explicit lab resource override after memory measurement; 4096 is source provenance, not a promise for 11 GB. |
| Robot: A `ame2/ame2/assets/unitree.py:12-177` | **Adapt by user decision**: use M `get_g1_robot_cfg()` and `G1_ACTION_SCALE`. Do not load USD, AME-2 DC motors, gains, or scale 0.25. Detailed consequences below. |
| Action transform: A E:169-176 | **Adapt** 29 raw actions to mjlab joint order, clip raw input at [-100,100], use default-pose offset and M per-joint scale. Keep M nominal gains and armature. |
| Delay: A `ame2/ame2/tasks/mdp/actions.py:20-72` | **Adapt** per-env inclusive integer delay 0..1 sampled on reset, history seeded from processed actions. Shift history in `apply_action` at every physics substep, not once per policy step: effective maximum delay is 5 ms, not 20 ms. M `src/mjlab/envs/manager_based_rl_env.py:421-427` invokes actions there. |
| Two height scans: A E:71-96 | **Adapt** root `base` -> M `pelvis`, yaw aligned, offset (0.5,0,20), ground only, 0.08 m grid over 2.0 x 1.12 m, `ordering="yx"`, 26 x 15 = 390 cells; relative coverage x [-0.5,1.5], y [-0.56,0.56]. Actor drift [-0.04,0.04], clean critic scan. Actor scanner updates every policy step. Preserve actual ray ordering and height reference, not merely map shape. |
| General contacts: A E:83-85 | **Adapt** all robot links, history 4 physics samples, air/contact timers. M `src/mjlab/sensor/contact_sensor.py:94-157,218-219` supports net world force and history, but layout is [B,body,history,xyz], unlike A [B,history,body,xyz]. Explicit name mapping and transpose/reductions required. Avoid using mjlab's default foot-only contact stack. |
| Pair-filtered self contacts: A E:98-128 | **Adapt** left/right knee pair, left/right ankle-roll pair, torso against bilateral shoulder-roll/yaw, elbow, wrist-pitch links. M secondary regex resolves to a single element under default policy; create pair sensors and aggregate norms per pair before sum and history max. Do not replace the torso group with a cancelling net force across all arms. |
| Body acceleration: A `ame2/ame2/tasks/mdp/acceleration.py:22-114` | **Adapt** finite differences of body positions, then differences of those velocities over elapsed sensor time; seed position/velocity history and blank first two updates after reset. Preserve lazy-update cadence rather than substitute simulator acceleration or qacc. Both reward and hip guard read this sensor. |
| Materials and solver: A E:53-58,677-682; A `assets/unitree.py:16-27` | **Not possible in mjlab** to reproduce PhysX solver iterations, depenetration limits, GPU rigid-patch/collision-stack capacities, and multiply-combined separate static/dynamic friction literally. Map collision capacities to M settings; represent friction/restitution as closely as MuJoCo permits and record the effective contact rule. Do not claim trajectory parity. |
| Lighting/viewer: A E:59-63,135-140,700-705 | **Adapt** optional mjlab viewer/material presentation. Isaac Nucleus MDL/HDR assets are not simulator inputs to the teacher and need not be downloaded. |

## Observations and normalization

All terms below are active in the teacher. Actor includes simulated base linear
velocity; the earlier deployment actor's omission is not part of this baseline.
Do not enable empirical normalization: A N:229-230,1177-1178 are no-ops.

| Group / source | Inventory and disposition |
| --- | --- |
| `teacher_prop`: A E:242-266; O:40-81 | **Adapt** root body-frame linear velocity (3, uniform +/-0.1), angular velocity (3, +/-0.2), projected gravity (3, +/-0.05), joint position minus default (29, +/-0.01), joint velocity minus default (29, +/-1.5), previous raw action (29, clipped +/-50), goal observation (4). Order fixed; 100 features, versus 82 for 23 joints. Corruption enabled. Root-link versus COM velocities must be explicitly reconciled. |
| Goal observation: A O:263-298 | **Copy as is** [x,y,sin(yaw error),cos(yaw error)], radial xy cap 2 m for actor and freshly random yaw in [-pi,pi] whenever farther than 2 m. Critic uses uncapped xy and actual yaw. No sinusoidal frequency expansion. |
| Previous action/time: A O:248-255; E:257-262 | **Adapt** read the equivalent of `action_manager.prev_action` (not the current or delayed motor target). **Copy as is** normalized time left `1 - episode_length_buf/max_episode_length`, critic only. Actor has no time-left feature. |
| `teacher_mapping`: A E:229-239; O:120-196 | **Adapt** retain [B,26,15,3] xyz tensor, not a flattened scan or a 4-channel student neural map. z = hit world z - source sensor position z + 0.74. Invalid hits use lowest valid z plus a per-env uniform bias [-1.5,-0.65]; all-invalid fallback minimum -10. Clip z [-1.5,1.5], then add per-cell uniform xyz noise [+/-0.001,+/-0.001,+/-scheduled z]. Build xy coordinates including scanner xy offset. Preserve coordinate-to-ray association with explicit grid tests. |
| `critic`: A E:183-226,317-318; O:89-117,306-379 | **Adapt** same nine base features + q-relative/qd-relative/previous-action (3 x 29), uncapped goal (4), normalized time left (1), mass-selected contact bits (B features), 390 clean height cells. Dimension = 491+B. No observation corruption despite noise declarations on individual terms. Heights use +0.74, invalid bias [-10,-10], clip [-1.5,1.5]. Contacts: default mass >0.1 kg, ignore IMUs/d435/mid360, history max norm >1 N, mapped in asset name order. B must be derived and saved from the actual M model, not assumed to be source's hard-coded 26. |
| Map noise curriculum: A U:242-261, E:640-646 | **Adapt** z-noise half-width grows linearly 0 ->0.05 over 48,000 policy steps; x/y half-width stays 0.001. Custom noise is generated inside the observation function; disabling group corruption alone does not necessarily switch it off (see play caveat). |

Supplemental I `sensors/ray_caster/ray_caster.py:216-249,274-280` confirms
`pos_w` stores the tracked body pose plus drift, while the configured20 m offset
is added to ray starts separately. Subtract the body/drift height, not the20 m
ray-launch height. I `sensors/ray_caster/patterns/patterns.py:36-53` confirms
ordering `yx` means meshgrid indexing `ij`, consistent with A's xyz construction.
A fixture must still verify M `src/mjlab/sensor/raycast_sensor.py` produces the same
association and drift reference.

## Goal sampling and reset lifecycle

| Item / source | Disposition |
| --- | --- |
| Safe goal sampler: A `ame2/ame2/tasks/mdp/commands.py:18-90`, E:153-162 | **Adapt** terrain target flat patches indexed by current level and type. Filter patches in the world +x cone relative to terrain env origin: `abs(y) <= x*tan(cone)+0.1`; uniform sample among matches, otherwise any valid target patch. This is not a cone about the robot's current heading, and the source has no additional explicit `x>0` test. Add robot default root height to patch z. Heading uniform [-pi/3,pi/3], `simple_heading=False`, resample interval (16.01,16.01) s, giving one goal per full episode. Vectorization may replace Python loops without changing probabilities. |
| Inherited pose command behavior: A commands.py:11,18,38,58 | **Adapt** implement inherited world target, yaw-frame relative xyz/heading, update/metrics/reset buffers in mjlab CommandTerm. `valid_targets` comes from terrain.flat_patches["target"] (I `envs/mdp/commands/pose_2d_command.py:148-173`); relative position uses inverse yaw quaternion and heading uses wrapped target-minus-root yaw (I:118-122). Recheck against the final runtime commit before parity claims. |
| Root reset: A E:374-388, V:337-362 | **Adapt** default M root pose plus terrain origin and uniform x/y +/-0.2 m; roll/pitch/z offset zero; yaw curriculum overrides configured +/-3.14/4. All six root velocities uniform +/-0.5 added to defaults. Preserve terrain's returned spawn origin; no replacement center/stone snap sampler from S. |
| Joint reset: A E:390-397, V:365-391 | **Adapt** independently scale M default joint positions by uniform [0.5,1.5], clamp to M soft position limits, set joint velocity zero. Default-zero wrist joints remain zero at reset. |
| Lifecycle: M `src/mjlab/envs/manager_based_rl_env.py:433-464` | **Adapt** terminations and rewards precede auto-reset; commands are recomputed after reset/forward. Curriculum must judge the ending episode's goal/distance before origin/command resampling. Capture per-term rewards before any buffer can be reused. Audit stale command/kinematic timing against Isaac rather than changing evaluation order casually. |

## Rewards: complete active table

All 23 configured terms below have nonzero weights and therefore require 23
critic outputs. These are reward **rates**; multiply each weighted component by
policy dt = 0.02 exactly once, including termination penalties. The component sum
must equal the scalar environment reward. Source runner A
`rsl_rl/rsl_rl/runners/on_policy_runner.py:93-101` explicitly multiplies `_step_reward`
by dt. M `src/mjlab/managers/reward_manager.py:34-48,116-133` uses the same rate
convention by default. No mjlab velocity-task rewards may leak into this stack.

For every row, **adapt** means port the source formula with mjlab state/sensor APIs
and name-based selections; retain listed weight/constants. Pure tensor kernels
inside those adapters can be copied as is. `d` means goal xy norm, `h` yaw error,
`t` seconds left. Source E line ranges define the selection and weight; R ranges
define the actual computation.

| Term | Weight | Source A | Disposition / exact behavior to preserve |
| --- | ---: | --- | --- |
| `ame2_position_tracking` | 100 | E:413-415; R:219-236 | **Adapt** `1/(1+(d/2)^2) * 1(t<4)/4`. |
| `ame2_heading_tracking` | 50 | E:416-418; R:239-259 | **Adapt** `1/(1+h^2) * 1(t<2)/2 * 1(d<0.5)`. |
| `ame2_move2goal` | 5 | E:419-428; R:180-216 | **Adapt** 1 if d<0.5 or torso xy speed in [0.3,2.0] and cosine toward goal >0.5; torso world velocity rotated by root full quaternion. |
| `ame2_standatgoal` | 5 | E:429-436; R:262-304 | **Adapt** d<0.5 and abs(h)<0.5, times `exp(-(missing-foot-fraction + 1-gz^2 + mean(abs(q-q_default)) + d)/4)`. Feet contact uses history max norm >1 N. |
| `early_termination_penalty` | -500 | E:439-443; R:35-59 | **Adapt** count simultaneous `early_.*` termination terms; zero if timeout also true. Not a single Boolean death penalty. |
| `undesired_spinning` | -1 | E:445-449; R:352-365 | **Adapt** abs selected head world yaw rate >3 rad/s; M has no separate head body, see robot differences. |
| `undesired_leaping` | -1 | E:450-460; R:368-396 | **Adapt** any of four history substeps with neither foot >1 N, critic raw scan height range <0.3 m, episode time >=0.2 s. |
| `undesired_non_foot_contacts` | -1 | E:461-468; R:399-412 | **Adapt** count selected non-ankle links with history-max force >1 N plus first-contact counts when air time tracked; retain source negative-lookahead exclusions. |
| `undesired_stumbling` | -1 | E:469-473; R:415-426 | **Adapt** per selected link, history-max horizontal norm >1.1*history-max vertical force +1 N; sum indicators. All selected links, not just feet. |
| `undesired_slippage` | -1 | E:474-483; R:429-463 | **Adapt** count selected links with current contact time >0.025 s and xy link speed >0.3 m/s. Force threshold parameter is declared but unused in the function; do not invent a new force gate. |
| `undesired_self_col_knee` | -1 | E:484-491; R:466-482 | **Adapt** history maximum of sum of per-pair force norms >1 N for knee pair. |
| `undesired_self_col_torso` | -1 | E:492-499; R:466-482 | **Adapt** same formula for torso/arm pair sensors; sum pair norms before history max. |
| `undesired_self_col_ankle` | -1 | E:500-507; R:466-482 | **Adapt** same formula for ankle-roll pair. |
| `base_roll_rate` | -0.1 | E:510-514; R:307-318 | **Adapt** squared torso-local roll rate. |
| `joint_regularization` | -0.001 | E:515-519; R:321-335 | **Adapt** sum(qd^2)+0.01*sum(applied_tau^2)+0.001*sum(qdd^2), all 29 joints. |
| `action_smoothness` | -0.01 | E:520-523; R:174-176 | **Adapt** sum((current raw action - previous raw action)^2). |
| `link_contact_forces` | -1e-5 | E:524-531; R:338-350 | **Adapt** mean over history of per-body force norms, cap at 800 N, square positive excess above fixed 400 N and sum. Keep 400 constant; do not silently replace by M mass*g. |
| `body_lin_acc_l1` | -0.001 | E:532-536; R:65-101 | **Adapt** sum of body acceleration vector norms from FD sensor (despite the L1 name), selected links excluding d435/mid360, masked to default mass >=0.1 kg. |
| `joint_pos_limits` | -1000 | E:538-541; R:505-520 | **Adapt** sum positive q-0.95*qmax and 0.95*qmin-q, using M hard joint limits, not generic soft-limit reward. |
| `joint_vel_limits` | -1 | E:542-545; R:523-551 | **Adapt** sum positive abs(qd)-0.9*velocity limit. BuiltinPositionActuatorCfg lacks A's actuator velocity_limit interface; explicitly map M ElectricActuator specs by joint family (37/32/20/22 rad/s; waist/ankle 5020 families). Do not let absent values become zero limits. |
| `joint_torque_limits` | -1 | E:546-549; R:554-582 | **Adapt** sum positive abs(applied_tau)-0.8*M effort limit, all 29 joints; use actuator force mapping rather than A's DCMotor fields. |
| `ame2_optional_uppershaping` | -1 | E:552-560; R:584-607 | **Adapt** shoulder pitch/roll/yaw and elbow squared error from M default pose; multiplier 1 on raw scan elevation range <0.3, else 0.1. Active despite optional name; wrists are not added to this selector. |
| `ame2_optional_foot_shaping` | -1 | E:562-570; R:610-641 | **Adapt** sum squared wrapped foot-to-torso yaw differences; factor 1 if abs(root body-frame vx)>0.3, else 0.1. Active despite optional name. |

The table contains **23** terms (4 task + 9 event penalties + 5 regularizers +
3 limit penalties + 2 shaping terms). Derive K from active term names and assert
**K=23** for this exact config. Do not count the MoE's 16 experts as value heads.

## Terminations and curriculum

| Item / source A | Disposition / behavior |
| --- | --- |
| Timeout E:576, D:31-33 | **Adapt** episode buffer >=800; timeout classification preserved for PPO bootstrapping. No early termination on goal arrival. |
| `early_gravity` E:577-586, D:37-76 | **Adapt** after 0.2 s: abs(gx)>0.985 OR abs(gy)>0.7 OR gz>0, root body (`base` -> `pelvis`). |
| `early_hip_acc` E:587-596, D:111-177 | **Adapt** after 1 s: either hip-pitch link abs(vertical FD acceleration)>100 m/s^2 AND matching left/right foot history max force >1 N. Pair by names, not independent sensor ordering. |
| `early_illegal_contact` E:597-604, D:81-107 | **Adapt** after 1 s: torso or pelvis-contour mean-over-history force norm >400 N. M pelvis collision represents source pelvis-contour, see mapping below. Not a maximum-force or all-non-foot-contact death rule. |
| `early_stagnation` E:605-613, D:180-230 | **Adapt** non-overlapping 5 s snapshot windows; 3D root displacement <0.5 m and goal xy distance >1 m. Refresh on episode buffer <=1 and every check. Not sliding progress-to-goal or a velocity guard. |
| Terrain ladder E:620-623, U:292-383 | **Adapt** reset-time final xy distance: success=(d<0.5 and tleft<4); per-env EMA=0.8*old+0.2*success, initially zero. Promote when d<0.5 AND EMA>0.5; demote if d>4.0. Promotion itself has no extra tleft condition. Keep EMA across episodes. Update origins with level floor0; promotion past the final row draws a uniform random row (I `terrains/terrain_importer.py:314-329`). Log per-family mean level and success, accounting for repeated terrain columns. |
| Initial yaw E:624-631, U:175-187 | **Adapt** uniform yaw interval grows from 0 to +/-pi over 24*2000=48,000 policy steps. Explicit runtime setters replace Isaac dotted-path mutation. |
| Goal cone E:632-639, U:190-204 | **Adapt** half-angle 10 ->45 degrees over 48,000 policy steps; applied about world +x at env origin, not root heading. |
| Mapping noise E:640-647, U:242-261 | **Adapt** only final custom-noise list element z grows 0 ->0.05 over 48,000 policy steps. No goal-distance curriculum. |

## Domain randomization and inactive hooks

| Source A | Disposition |
| --- | --- |
| E:326-336; V:118-185 | **Adapt** startup all-link materials, static/dynamic friction each [0.3,1], restitution zero, 64 buckets. **Not possible in mjlab** to retain two independent Coulomb coefficients and PhysX multiply combine exactly; document MuJoCo effective friction and geom priority/mixing, including M foot priority. |
| E:338-346; V:186-247 | **Adapt** startup torso mass addition uniform [-1,3] kg. Inspect source inertia reset/recompute semantics and use M model-field randomization consistently. |
| E:348-355; V:248-274 | **Adapt** startup torso COM offsets x/y +/-0.02 m, z +/-0.04 m. Preserve inertial versus body/link frame semantics. |
| E:357-368; V:531-591 | **Adapt** independent uniform multipliers [0.85,1.15] for stiffness, damping, armature about M nominal values. Keep nominal M robot; implement equivalent variation for builtin position actuator gain/bias and dof armature fields. Never transfer AME-2 nominal gains. |
| E:169-176; actions.py:37-65 | **Adapt** action delay randomized 0..1 physics substeps per episode as above. |
| E:399-405; V:668-689 | **Adapt** preserve assistive-force reset hook's effective no-op: returns if `env.assistive_force` absent. No active assistive-force curriculum appears in E:617-647, so baseline applies no assistance. Do not accidentally enable U:385-443. |
| E:370; V:616-665 | Excluded inactive hook: optional collider offset randomization is not enabled. Do not enable it during port. |
| V:40-117,275-336,393-490 | Excluded inactive helpers: body scale, gravity randomization, velocity pushes, alternate resets. In particular there is **no active push_robot event** in this teacher, despite play config setting it to None. |
| R:104-173,485-502,644 onward; U:29-164,207-239,271-289 | Excluded helpers not referenced by teacher: generic torque/velocity/acceleration costs, foot-distance self-collision proxy, torso/front-hind shaping, velocity terrain ladder, alternate noise schedules. |

## Terrain set and flat-spot sampler

A T:14-22 defines 12 x 12 m tiles, 10 rows x 60 columns, 10 m outer border,
heightfield horizontal/vertical scales 0.1/0.005 m, slope threshold 0.75, no cache.
The 12 nonzero family proportions sum to 1; pit/peak/test courses have zero weight.
Do not substitute the earlier project's smaller gap board or generic mjlab stairs.

Every terrain row below is **adapt**: preserve the source geometry construction,
difficulty interpolation, optional floors/holes, RNG distributions and returned
spawn height; replace Isaac config/decorator/mesh output with local mjlab terrain
adapters. Pure NumPy geometry construction is **copy as is** where possible.
Mesh boxes must remain separate collision pieces; one convex hull for a whole
stone field would fill gaps. Heightfields must preserve quantization and steep
edges; nonconvex perturbed tops require validated decomposition/tessellation.

The target-patch column is `count; radius; max height difference; x range; y range`,
all distances in m and ranges relative to tile center. These are the actual source
settings, including intentionally loose flatness thresholds.

| Family / proportion | Geometry source A and main parameters | Target patches (A T lines) |
| --- | --- | --- |
| rough / .05 | G:105-156; slope up to 20 deg, roughness .16, undulation resolution 3, .25 border | 30; .2; .35; [0,5.5]; [-5.5,5.5] (24-40) |
| stair_down / .05 | G:159-264 `pyramid_stairs`; step .05->.27, random width [.27,.35], border 2, platform 2, holes/passages [.8,1.8], random walls probability .35, height [.4,1.8], thickness [.05,.2] | 30; .2; .35; [1,6]; [-.2,.2] (41-55) |
| stair_up / .05 | G:266-357 `pyramid_stairs_inv`; same cfg, inverse structure, randomized slab thickness .02..step-height; preserve actual geometry despite naming | 30; .2; .35; [1,6]; [-.2,.2] (56-70) |
| boxes / .05 | G:360-418; 20 additive/subtractive random boxes, size [.8,2], height amplitude .05->.3, central platform 2, dilation .1 | 30; .2; .35; [0,5.5]; [-5.5,5.5] (71-89) |
| obstacles / .05 | G:421-506; 20 deg slopes, resolution 3, density up to .5/m^2, heights [.2,2], sizes [.3,.8], platform 2, dilation .1 | 30; .2; .35; [2,5.5]; [-5.5,5.5] (90-109) |
| climb_up / .20 | G:19-103; height .1->.65, wall x=2.5, 4-5 rotated boxes and perturbed tops, rough enabled | 30; .3; .15; [2.6,5.5]; [-3,3] (110-126) |
| climb_down / .05 | G:509-584; height .2->.88, wall x=1, rough enabled, source returned raised origin | 30; .3; .15; [2.6,5.5]; [-3,3] (127-143) |
| consecutive / .05 | G:586-593,687-785; min height .05, two maxima .35/.35, offsets (.8,1.7,2.2,3.1), rough off | 30; .3; .15; [4,5]; [-4,4] (144-161) |
| gap / .05 | G:595-602,787-828; gap .18->1.2, x=1, platform thickness 2, far-side height +/- .25*gap | 30; .3; .1; [1.8,5]; [-3,3] (162-178) |
| pallets / .05 | G:634-644,882-962; rotated slats, height 0->.2, width .4->.16, gap .16->.24, platform/border 2 | 30; .3; .3; [3.5,5.8]; [-5,5] (179-196) |
| beam / .05 | G:605-613,830-880; gap 2, x=1, width .5->.17, platform thickness 2.5, rpy amplitude .087*difficulty | 30; .3; .3; [4,5.8]; [-.5,.5] (197-210) |
| stones / .30 | G:616-631,964-1090; cell box size .71->.41, per-side shrink .08->.12, height noise .01->.06, row shifts, xy noise gap/1.1, sink/rise ratios .06/.04, +/-1.5 m special stones, central platform 1.4, boundary 2, flat rise [-.05,.15] | 30; .3; .3; [1,5.8]; [-5,5] (211-231) |
| pit / 0 | G:676-680,1214-1259; width 1.8, depth .5 | 30; .5; .35; [2,5.5]; [-.5,.5] (232-246) |
| peak / 0 | G:682-685,1261 onward; width 1.8, height 1, difficulty agnostic | 30; .5; .35; [2.4,5.5]; [-.5,.5] (247-261) |
| test_1 / 0 | G:647-662,1092-1157; cylinder test course, source cfg defaults retained | 10; .1; .1; [5.65,5.66]; [.7,.71] (262-274) |
| test_2 / 0 | G:665-673,1159-1212; sparse climb test course, source cfg defaults retained | 10; .1; .1; [4.5,4.51]; [-.02,.02] (275-287) |

Gap/beam/pallets/stones inherit probability .5 of a floor at a uniform height
[-1.5,-.65] (G:595-644); preserve this, including voids on the other half. The
stones gap parameter shrinks **each side** of the cell: actual free gap is not
simply the named scalar. Preserve center platform perturbation and source origin.

Two infrastructure adaptations are mandatory:

1. **Terrain allocation:** M `src/mjlab/terrains/terrain_generator.py:60-98,256-274`
   uses one column per cfg, weights for env allocation, and deterministic
   `row/(rows-1)` difficulty. Source requests 60 columns with family assignment
   inherited from Isaac's terrain generator. Create a local generator/importer
   adapter retaining all 60 independent column realizations, source family-column
   assignment and row difficulty sampling. Supplemental I `terrains/terrain_generator.py:235-266` confirms column family = first cumulative proportion greater than `column/60+.001`; difficulty = `(row+uniform[0,1))/10`, scaled to the difficulty range. This yields3 columns per .05 family,12 climb_up columns,18 stones columns.
   Do not let zero-weight test entries create training columns merely because M
   iterates all cfg keys. Maintain column->family metadata for logging/curriculum.
   Reduced boards, if needed for 11 GB, must be explicit resource experiments,
   not silently described as the faithful baseline.
2. **Flat patches:** M stores `TerrainOutput.flat_patches` at
   `terrain_generator.py:50-57,327-337`; config alone does not generate them.
   Missing outputs silently fall back to spawn origin. Implement a local mesh
   raycast/rejection sampler preserving A target ranges, radius, flatness,
   validity, count, and world placement for every level/type. Do not rely on M's
   heightfield-only helper for mesh gaps/tilted beams, or accept spawn fallback as
   a valid goal. Supplemental I `terrains/utils.py:133-273` supplies the concrete sampler:
   clamp xy search bounds to mesh bounds about the returned terrain origin;
   cast down from z=100 at10 ring angles from linspace(0,2*pi,10), including the
   repeated endpoint, per radius; reject any hit outside origin-relative z bounds
   or ring max-min above the threshold. Store the last ring hit's height, not a
   center ray height; retry invalid candidates up to10,000 times then raise.
   Return patches relative to origin, then account for generator placement.
   No extra center-surface test or filled-disk test should be invented. Verify
   miss/NaN handling against the final runtime and use a reproducible RNG. Store patch arrays in memory; no motion data required.

## Actor, MoE critic, PPO and runner

| Component / source A | Disposition |
| --- | --- |
| Actor map encoder N:17-182 | **Copy as is** network math: xyz FC 3->16 ELU; z-only 5x5 zero-padded CNN 1->8->48 with ELUs; concat 64->96 ELU per cell. Preserve all 390 cells (no pooling/downsampling before attention). **Adapt** constructor dimensions and TensorDict plumbing. |
| Actor prop/context/attention N:73-85,166-182; `rsl_rl/rsl_rl/modules/ame2_modules.py:20-47` | **Copy as is** two-hidden-layer [512,512] ELU MLPs: prop 100->128; local feature MLP 96->64->64 then max over cells; concatenate prop/global 192 ->[512,512]->96 query; dense MultiheadAttention embed96,32 heads, query length1; concat attention96+prop128+global64 ->[512,512]->29 output. |
| Distribution N:87-100,193-239; C:154-159 | **Copy as is** diagonal Gaussian, learned state-independent log std initial std1, summed action log-prob/entropy/KL. No tanh squashing. **Adapt** 29 outputs; raw policy distribution versus action-clipping distinction retained. Actor observation normalization is a no-op. |
| Attention backend `rsl_rl/rsl_rl/modules/ame2_modules.py:6-17` | **Copy as is** math SDPA wrapper; optional attention visualization combines MHA weights and max-pool one-hot counts (N:175-177). No gaze crop or student history. |
| Critic N:1046-1195; C:160-163 | **Copy as is** soft MoE, 16 independent [512,512] ELU experts each outputting K values, [512,512] router ->16 logits, softmax weighted sum of all experts. **Adapt** K=23 active reward terms and actual critic dimension. This is neither 16 reward groups nor one separate expert per term. No critic normalization. |
| Multihead construction P:650-668; storage.py:130-170 | **Adapt** derive ordered K from manager active term names, allocate per-term rewards/values/returns [T,N,K], scalar combined advantages [T,N,1]. Persist ordered names in metadata; fail on mismatch. Local modules must not overwrite installed rsl_rl files. |
| Reward bridge `rsl_rl/rsl_rl/runners/on_policy_runner.py:93-103`; P:200-241 | **Adapt** supply weighted dt-scaled vector via extras; clone before timeout modification, assert component sum matches scalar reward, retain done/timeout and reset behavior. |
| GAE P:244-270 | **Copy as is** gamma .99, lambda .95, per-head GAE/return, then sum `(returns-values)` over heads, then normalize combined advantages across whole rollout using sample std +1e-8. No separate head normalization. Per-minibatch normalization defaults false (C:102). |
| PPO settings C:148-186 | **Adapt** runner config: seed42 (C:120-122), 24 steps/env, 5000 iterations, save every2000, 5 epochs,4 minibatches, LR1e-3, adaptive KL target .01, ratio/value clip .2, value coef1, gradient norm1. Keep settings unless a separately documented resource knob changes batching. |
| Surrogate/KL P:384-430 | **Copy as is** clipped surrogate max, KL >2*target divides LR1.5 to floor1e-5, KL <target/2 and >0 multiplies1.5 to cap1e-3. Value loss mean over sample/head of max(unclipped squared error, clipped squared error); when >100 multiply by `100/value_loss.detach()` (gradient renorm, not loss clamping or per-head normalization). |
| Entropy/gradients P:432,486-501,539-541 | **Copy as is** initial entropy .004, multiply .9999 once per PPO update, floor .001; separate actor and critic grad clipping at1. No RND or auxiliary loss for this teacher. |
| Symmetry C:180-185; P:302-321; `ame2/ame2/tasks/mdp/symmetry.py:16-224` | **Adapt** critic-only original+mirrored observations, repeat per-head targets/old values; actor batches unchanged, no mirror loss. Replace source 23-joint and 26-contact hard-coded offsets with name-based 29-joint/body permutations/signs and a y-axis map flip. Preserve scalar reward-head identity. Validate reflection involution and signs from M joint axes. |
| Muon / precision C:84-89; P:128-131,341-346; `rsl_rl/rsl_rl/utils/muon.py` | **Preserve** source hybrid Muon/AdamW grouping, settings and adaptive LR; default Muon. Only replace bf16 autocast/Newton-Schulz working precision with fp32 for RTX2080Ti. Adam remains a non-default experiment; cross-optimizer resume is rejected. See the complete optimizer contract and strict audit in docs/parity.md. |
| Checkpoint/resume P:573-607; runner.py:146-173 | **Adapt** local runner saves actor/critic/optimizer plus ordered reward names, joint/body ordering, source hashes, iteration and entropy schedule state. Match source load semantics: optimizer state restores, while scheduler LR/entropy scalars retain constructor values and RNG is untouched. Checkpoints/logs remain ignored and uncommitted. |
| Inference/export N:221-227,1197-1254; runner.py:174-225 | **Adapt** teacher TorchScript export with 29-joint metadata; ONNX is unimplemented upstream, so not a claimed source capability. M CLI integration must use the local custom runner. No pretrained 23-joint checkpoint compatibility. |

## Earlier goal code: useful mechanics, not replacement semantics

These references were read from S's requested branch via `git show`:

| S reference | Reuse decision |
| --- | --- |
| `src/ame/env_cfg.py:43,770,862` | Confirms G1 rough factory from M and unchanged base robot selection. Extract robot only; copying this env would bring velocity rewards and unrelated extensions. |
| `src/ame/mdp/goal.py:82-113,323-405` | Goal command conventions and four reward formulas are useful. Its sampler uses near/far radial goals, stone snaps, smaller board and resampling1e9; replace with A's flat-patch sampler/16.01 s. Its stand reward uses current `found`, unlike A's four-sample force threshold, so adapt contacts. |
| `src/ame/mdp/goal.py:413-451` | Snapshot stall implementation is reusable after checking M position convention and precise reset timing; retain A 3D displacement and thresholds. Do not copy velocity_stagnation or other extensions. |
| `src/ame/mdp/goal_reach.py:132-203` | Goal ladder EMA/promotion math is useful, but strip inherited floor/hold settings and verify family logging for 60 columns; restore A demotion distance4.0. |
| `src/ame/env_cfg.py:626-654`; `src/ame/mdp/goal_reach.py:39-68,106-128` | Earlier code scales down demotion to2.4, adds distance growth and optional sinusoidal goal features. Exclude all three: they are not A's teacher. |

## Every robot-driven difference to carry into implementation

This list describes configuration differences and their direct consequences;
simulator-wide limitations are separate below. Source comparison is A
`ame2/ame2/assets/unitree.py:12-177` and symmetry.py:85-222 versus M
`src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py:91-286` and its
`xmls/g1.xml:61-290`.

1. **29 controllable joints instead of23:** add bilateral wrist roll/pitch/yaw.
   Resolve joint names/order from M (depth-first MJCF rather than source PhysX
   order); no fixed 23-element indices. Actor action mean/logstd, delayed buffers,
   action history and optimizer parameter shapes change.
2. **Larger proprioception:** each of q,qd,previous-action gains six features;
   actor prop82->100; critic gains18 before any changed contact-body count.
   Critic input491+B, with B determined from M masses and body names. Encoder
   prop first layer, expert/router first layers, output layer and distribution
   shapes change; source checkpoints cannot load directly.
3. **M actuator model:** builtin position actuators with M torque saturation,
   gain/damping, reflected inertia and parallel-linkage waist/ankle treatment;
   not explicit source DC motor torque-speed envelope (source saturation_effort
   is1.25*effort limit). Preserve M model/limits; runtime gain randomization acts
   on its fields. Applied torque/qdd and resulting limit/regularizer costs differ.
4. **M action scale:** `G1_ACTION_SCALE = .25*effort_limit/stiffness` per joint
   family (M constants.py:278-286), not constant .25 rad. Keep default offsets,
   source raw clipping and substep delay around this transform. Raw smoothness
   coefficient stays -.01; physical target changes per unit action differ.
5. **M default pose/height:** `KNEES_BENT_KEYFRAME` (M:198-210,264-275): height
   .76 m; hip pitch-.312, knee.669, ankle pitch-.363, elbow.6, shoulder pitch.2,
   shoulder roll +/-.2, other joints default zero. A uses .78 m, -.30/.62/-.33,
   elbow.30, shoulder pitch.35, roll +/-.16. This changes joint-relative zeros,
   reset scaling distribution, action offsets, stand mean deviation and upper
   shaping reference. Root z offsets for spawn and sampled goal use M defaults.
   Keep scan offset .74 unchanged pending parity measurement; do not retune it
   just because root height changed.
6. **Limit arrays differ:** M hard joint ranges, soft factor.9, M effort limits
   including wrist5 Nm for pitch/yaw, and explicit spec mapping for velocity
   limits. Retain source penalty fractions .95/.9/.8 and weights. Rewards that
   sum over all joints include wrists; stand term averages over29. Source upper
   shaping still selects only eight shoulder/elbow joints.
7. **Root/body mapping:** source `base` -> M `pelvis`; source separate
   `pelvis_contour_link` collision -> pelvis body geometry. `head_link` is a
   mesh fixed into M torso, with no separate body in the MJCF. For spinning,
   torso world angular velocity is its rigid attachment's angular velocity;
   record this alias explicitly. No zero/missing sensor tolerated.
8. **Body inventory and inertial geometry:** M MJCF masses, COM, inertia, link
   frames, collision approximations and wrist bodies replace source USD and
   attached lidar/camera/IMU bodies. There are no teacher lidar sensors to add.
   Mass>.1 contact selection, body acceleration/link-force sums, non-foot/stumble/
   slip selections and torque/acceleration distributions change accordingly.
   Fixed visual head/contour contacts belong to parent bodies, so per-link counts
   may merge. Emit a body-selection manifest and mark merged contributions;
   exact source separate-body signals cannot be reconstructed from parent net
   forces alone.
9. **Contacts/self collisions:** use M full-collision config and foot geoms/sites,
   not source USD meshes. M foot collision is seven geoms per foot with priority1,
   friction.6, condim3; non-foot self contacts condim1 (M:217-225). Map bilateral
   ankle-roll and knee bodies directly; torso-arm includes named wrist-pitch
   links, while new wrist bodies enter the all-body costs according to selectors.
   Do not add general all-self-collision death from M's velocity task.
10. **Symmetry:** regenerate permutations/signs by29 joint names/axes; include
    wrist roll/yaw sign changes and pitch swaps after axis verification. Reflect
    only selected contact bodies; M lacks source26-body layout. Mirror q-relative
    states against M symmetric reference, and preserve per-term reward ordering.
11. **Randomization references:** torso mass/COM disturbances use M baseline
    masses/frames, actuator scaling uses M gains/armature, material distribution
    acts on M geoms. All numeric ranges stay the source values. Keep source fixed
    400 N reward/termination constants, so their relation to robot weight changes.
12. **Behavioral outcome:** changed inertia, collision topology, gains, reference
    pose, wrist freedom and action scale necessarily change dynamics, learnability,
    and reachable terrain difficulty. No automatic reward/terrain retuning is part
    of this baseline. Document measured consequences in future validation.

## Limits and unresolved parity questions

- **Not possible in mjlab:** exact PhysX trajectories/contact impulses and
  separate static/dynamic multiply friction, PhysX-only solver capacity controls,
  USD/Nucleus asset runtime. Implement the task mathematics and distributions,
  report backend differences. M's step documents one-substep-old derived states
  for rewards/terminations (`manager_based_rl_env.py:387-408`); include that in
  simulator timing comparisons.
- **Needs implementation proof, not impossible:** nonconvex perturbed mesh tops,
  preserved holes/vertical faces, source ray/height origin, self-contact pair
  aggregation, COM versus link velocities, FD sampling cadence, and efficient
  60-column terrain allocation. No evidence justifies dropping these items.
- **Inherited Isaac revision:** supplemental local I2.3.2 resolves the pose
  command, grid ordering, ray-start/body-height distinction, flat-patch rejection,
  terrain allocation and rollover rules above. A names2.3.2 but does not lock its
  precise commit; confirm I is the intended runtime before exact parity claims.
  A contains imports, not a complete vendored Isaac runtime. Fixtures remain
  necessary for actual MuJoCo geometric/contact equivalence.
- **Source play caveat:** A E:713-754 selects50 envs, a2x2 stones board at .93,
  disables four startup randomizations and group corruption, sets delay/drift0,
  disables three schedule terms but leaves terrain ladder active. Custom map
  noise is injected inside O, not a framework NoiseCfg; simply toggling corruption
  may leave xyz noise. Treat exact source play and a fully clean evaluation mode
  as separate explicit configurations later, not an undocumented training change.
- **Packaging mismatch already present upstream:** S `uv.lock:1074-1076` records
  MuJoCo3.11.0, while M `pyproject.toml:40-41` declares `~=3.8.0` and S overrides
  that cap (`pyproject.toml:50-52`). This skeleton pins3.11.0 exactly with the
  matching override; it does not install or upgrade MuJoCo. The lock also pins
  mujoco-warp3.8.0.2 at88b55fc, despite M's newer declared lower bound. Verify a
  clean uv resolution on the lab machine; do not fix conflicts by upgrades.
- **11 GB budget is unmeasured:** 16 experts with per-term outputs and a390-cell
  actor map require memory profiling. Start tiny smoke cases, then bounded lab
  allocation probes. No laptop training or claim that4096 envs fits2080Ti.

## Work plan and exact files to create later

The current package has docstring-only namespace files under `src/ame2_mjlab/`
(`mdp`, `sensors`, `terrains`, `learning`, `tasks/g1`) and an empty test directory.
No runnable task is registered. Root files now: AGENTS.md, PORT.md, README.md,
pyproject.toml, .python-version, .gitignore, LICENSE, NOTICE and the preserved
RSL-RL license. No dependency installation or lock regeneration in this step.

| Stage | Files to create/extend (relative to repo) | Completion evidence for the later stage |
| --- | --- | --- |
| 1. Freeze API and inherited behavior | `docs/parity.md`, `uv.lock`; extend `pyproject.toml`, `NOTICE` | Verify inherited Isaac helpers and source license headers; resolve the declared dependency/lock mismatch without MuJoCo upgrades; record exact dependency versions and robot joint/body manifest. |
| 2. Terrain geometry and targets | `src/ame2_mjlab/terrains/{config,generators,allocation,flat_patches}.py` | All12 active and4 zero-weight families represented; 60-column assignment/origins/difficulty tested; compare geometric heights, holes, origins, patch acceptance and sampling distributions against source fixtures across levels. No data committed. |
| 3. Robot/sensor adapters | `src/ame2_mjlab/tasks/g1/robot.py`, `src/ame2_mjlab/sensors/{contacts,height_scan,acceleration}.py`, `src/ame2_mjlab/mdp/actions.py` | Assert29 joints and exact M nominal actuator/pose/scale values; pair force/history reductions, grid ordering, drift, invalid rays, reset blanking and substep delay checks. Robot file only selects/maps M asset; no copied asset or new gains. |
| 4. Goal MDP | `src/ame2_mjlab/mdp/{commands,observations,rewards,terminations,curriculums,events,symmetry}.py` | Compare pure kernels to A/S on synthetic inputs; complete23-term weight/order manifest; final-step goal/curriculum order, snapshot stall, schedule endpoints, reset subsets and reflection involution verified. No imports of S's extensions. |
| 5. Networks | `src/ame2_mjlab/learning/{modules,models}.py` | CPU-forward/backward checks on real-shaped synthetic maps and29 actions;16 experts,23 outputs, no normalization, equivalent copied tensor outputs after weight transfer for matching test dimensions. |
| 6. PPO integration | `src/ame2_mjlab/learning/{storage,ppo,runner}.py`, `learning/muon.py` | Scalar reward equals component sum; sum-before-normalization GAE, timeout bootstraps, critic-only symmetry, renorm100, entropy schedule, KL LR boundaries and source resume semantics validated with synthetic rollouts. Use local classes, no patching site-packages. |
| 7. Assemble task/CLI | `src/ame2_mjlab/tasks/g1/{env_cfg,rl_cfg}.py`, extend task/package `__init__.py`, `pyproject.toml`; `scripts/{train,play}.py` if M custom runner hooks need wrappers | Register `Ame2-G1`/play equivalents; import/list config checks, short bounded reset/step smoke only. No training required to review assembly. |
| 8. Validation and lab handoff | `tests/test_{terrain,flat_patches,observations,actions,rewards,terminations,curriculum,symmetry,models,ppo}.py`, `docs/{validation,lab_run}.md`, extend README/NOTICE | Focused behavioral/parity tests, small lab memory probes then an explicit2080Ti config. All GPU evidence states env count/VRAM/timing. Long training only later on lab GPU. |

At every implementation stage, update NOTICE with actual source->target mappings,
preserve upstream copyright/license notices, and keep generated fixtures,
checkpoints, logs and all motion data out of Git. No changes to the reference
repositories are needed.

## Strict parity audit (Muon optimizer)

This file is a historical implementation inventory. The current classification of
every recorded difference, including robot changes and superseded terrain choices,
is in [docs/parity.md](docs/parity.md#strict-difference-audit). Its strict contract
supersedes the earlier optional-optimizer and lab-horizon decisions.
