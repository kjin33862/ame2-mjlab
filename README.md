# AME-2 on mjlab

A port of the AME-2 goal-reaching teacher (Unitree G1) to mjlab / MuJoCo-Warp.

## Overview

- Ported: the AME-2 map encoder, the mixture-of-experts critic (16 experts, 23 value outputs),
  all 23 reward terms, terminations, curricula, PPO with Muon in fp32, and critic mirror
  augmentation.
- The algorithm is unchanged. Tests compare formulas, networks and optimizer steps against
  the source code ([docs/validation.md](docs/validation.md)).
- Teacher only. The student, which uses a neural mapping, is not included.
- Robot: mjlab's 29-DoF G1, with its own actuators, gains and default pose.
- Measured on one RTX 2080 Ti (11 GB): 1024 envs on exact terrain take about 19 s per
  iteration, so 10k iterations take about 50–55 h.

## Differences from the source

| Change | Reason |
|---|---|
| Native terrain: boxes and heightfields rebuilt from the source meshes; stones as exact boxes | The source meshes do not run on MuJoCo-Warp; exact box stones prevent tunnelling |
| Static collision pairs, one shared height-scan BVH, heightfield contact cap 50 → 384 | MuJoCo-Warp memory and contact limits |
| 10×20 terrain board and 1024 envs (source: 10×60, 4096) | Fits an 11 GB GPU |
| Curricula and entropy decay scheduled by fraction of training | The source schedules assume 4096 envs × 5000 iterations |
| Optional terrain profile `lite` (stones as heightfields) | A cheaper approximation; see [docs/terrain_profiles.md](docs/terrain_profiles.md) |

Details: [docs/port_notes.md](docs/port_notes.md) and [docs/parity.md](docs/parity.md).

## Install

```bash
uv sync --frozen
```

MuJoCo is pinned to 3.11.0, and mjlab and mujoco-warp to fixed Git revisions (`pyproject.toml`).
Do not upgrade them.

## Usage

```bash
# Train (lab setup)
.venv/bin/ame2-train --profile lab --device cuda:0 --stones box --board-cols 20 \
    --num-envs 1024 --max-iterations 10000 --micro-batches 4 --log-dir logs/ame2/<run>

# Play a checkpoint, optionally exporting TorchScript
.venv/bin/ame2-play --profile lab --checkpoint logs/ame2/<run>/model_<it>.pt --export outputs/teacher.pt

# Evaluate every new checkpoint on the CPU (videos, success, gait metrics)
MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/eval_watcher.py \
    --run-dir logs/ame2/<run> --train-log logs/ame2/<run>.log --stones box

# Tests (CPU)
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests
```

For unattended runs with auto-resume, see `scripts/supervisor.py` and [docs/lab_run.md](docs/lab_run.md).
Source-comparison tests read ame2_minimal and IsaacLab checkouts from `AME2_MINIMAL_DIR` and
`ISAACLAB_DIR`. They are skipped when those checkouts are absent.

## Results

Training curves and evaluation videos: coming soon.

## License

GPL-3.0-only, derived from [ame2_minimal](https://github.com/leggedrobotics/ame2_minimal).
Third-party licenses are in [NOTICE](NOTICE) and [LICENSES](LICENSES).
AME-2: [arXiv 2601.08485](https://arxiv.org/abs/2601.08485).
