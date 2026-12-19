# Lab run

## Current setup

One RTX 2080 Ti (11 GB): lab profile, exact terrain with `--stones box`, a 10×20 board,
1024 envs, 10,000 iterations, 4 PPO micro-batches (exact gradient accumulation), with
diagnostics and the tunnelling / contact-cap stop rule on. Measured: about 19 s per iteration.

Unattended runs use the supervisor (`scripts/supervisor.py`). It starts the trainer from a
frozen copy of the repository, resumes from the newest valid checkpoint after a stop or crash,
and keeps the CPU eval watcher running. Use absolute paths; the trainer runs inside the snapshot:

```bash
setsid -f .venv/bin/python scripts/supervisor.py --run-dir "$PWD/logs/ame2/<run>" \
    --snapshot <frozen copy of this repository> --fresh
```

Defaults: `--max-iterations 10000`, `--save-interval 250`, `--micro-batches 4`,
`--max-restarts 4`. Extra trainer options go in `--extra-args '...'`. Logs:
`<run dir>/supervisor.log`, `logs/ame2/<run>_resume<it>.log` and `logs/ame2/<run>_eval.log`.
For a single detached trainer without the supervisor, use `scripts/launch_lab.sh`.

## History

The sections below are the original stage 8 handoff notes, kept for reference.

### Muon handoff

Muon is now the default: all ndim>=2 parameters use Muon; vectors use AdamW.
Both groups start at 1e-3 and follow the same adaptive-KL LR. All math is fp32.
See parity.md for settings, initialization evidence and the strict audit.

No GPU work was performed for this change. All measurements below are historical
Adam measurements and do not establish Muon memory, speed or training quality.
The active lab GPU is occupied; do not launch or probe it for this task.
The source 5000-update horizon and 2000-update checkpoint cadence are restored.
The old 10000/20000-update launches are superseded experiments, even at equal
sample counts. An Adam checkpoint cannot resume into Muon; use a fresh run.

### Stage 8 handoff — not executed here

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

Both profiles now request the source 5000 updates and save every 2000.
Settings match: seed 42, 24 steps, five epochs/four minibatches and hybrid
Muon/AdamW in fp32. Adam is an explicit non-default experiment. The runner logs locally to TensorBoard and saves ordered
reward/joint/body/source metadata, optimizer, completed updates and diagnostic
entropy/LR scalars. Resume matches source: optimizer state restores, scheduler
LR/entropy scalars stay at constructor defaults, and RNG is untouched. A resumed
`learn` call adds the configured update count, matching the source runner API.

No memory probe or launch was performed during stages 1–7 on this laptop.

### Stage 8 status (native terrain)

Measured on the lab RTX 2080 Ti at 1024 envs (`scripts/tools/lab_probe.py probe --micro-batches 4`):
peak process VRAM 10,294 MiB, 15.9 s per iteration, 44.1 h projected for 10,000 iterations.
The 44 target patches that fail on the native surface are kept unchanged (option A,
recorded in docs/parity.md).

Intended launch, once approved. Detached with setsid/nohup, since tmux is not installed on
the lab machine:

```bash
mkdir -p logs/ame2
RUN=lab_baseline_$(date +%Y%m%d_%H%M%S)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup \
  .venv/bin/ame2-train --profile lab --device cuda:0 --micro-batches 4 \
  --wandb-project ame2-mjlab --log-dir logs/ame2/$RUN > logs/ame2/$RUN.log 2>&1 < /dev/null &
```
