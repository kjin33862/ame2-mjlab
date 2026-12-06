# Stage 8 handoff — not executed here

Stage 8 requires the RTX 2080 Ti (11 GB), a compatible driver for the locked CUDA
stack, and a fresh repository-local `.venv` created with `uv sync --frozen`.
Do not upgrade MuJoCo or edit reference checkouts. Record the repository commit,
GPU/driver, loaded dependency versions and available VRAM before any launch.

First run the CPU regression suite (validation.md), noting any reference-fixture
skips. Then run a bounded GPU fixture smoke:

```bash
.venv/bin/ame2-train --profile lab --smoke --device cuda:0 --smoke-steps 3
```

Its JSON evidence records one environment, device, steps, time and GPU memory
fields. Torch's peak allocation excludes Warp/external allocations; also record
process/device VRAM. This labelled one-tile smoke does not establish full-board fit.

Next, perform bounded allocation probes **on the lab GPU only**, with the full
10×60 board unchanged. A lab probe harness is still needed: start with a small
explicit environment override, warm reset/step/rays, include actor+critic, the
24-step rollout buffers and a PPO minibatch/backward allocation. Record peak
process VRAM and timings at each tested count and release each probe process.
Stop processes only by PID. Keep probe outputs under ignored logs/outputs.

Measure static terrain construction/buffers separately from learning allocation;
fixed triangle vertices and convex collision pieces can dominate resources.
Check source geometry/targets, finite observations/rewards, 23-component scalar
sums, contact/constraint capacity, reset ordering and checkpoint metadata on the
actual GPU. Validate both closed and open terrain collision paths. The CPU
compatibility guards in parity.md must also hold on CUDA.

**1024 environments is provisional, not a measured safe count.** Resolve failures
before launch; do not shrink the board, fill holes, reduce experts/map cells,
retune terms or change precision to make an allocation pass. Any behavior-changing
alternative needs a user decision. Confirm and record the measured lab env count
before treating the lab profile as launch-ready. Source's 4096 is provenance,
with no claim that it fits this card.

After validation and the memory decision, the intended lab launch is:

```bash
.venv/bin/ame2-train --profile lab --device cuda:0 --log-dir logs/ame2/lab_baseline
```

The supplied lab profile requests 10000 updates; source requests 5000. All other
settings match: seed 42, 24 steps, five epochs/four minibatches, Adam/fp32 and
save interval 2000. The runner logs locally to TensorBoard and saves ordered
reward/joint/body/source metadata, optimizer, completed updates, entropy, LR and
RNG. Resume restores learning state, not exact simulator trajectories. A resumed
`learn` call adds the configured update count, matching the source runner API.

No memory probe or launch was performed during stages 1–7 on this laptop.
