# AME-2 on mjlab

Teacher-only port of `Ame2-G1`: mjlab's nominal 29-joint G1, AME-2 map encoder,
16-expert/23-output critic, local PPO, Muon (matrix weights) / AdamW (vectors) and fp32. No AMP, motion data or
student pipeline. [PORT.md](PORT.md) is the contract; stage evidence is in
[PROGRESS.md](PROGRESS.md).

| Profile | Environments | Iterations |
| --- | ---: | ---: |
| source | 4096 | 5000 |
| lab | **1024 provisional for Muon** | 5000 |

The profiles otherwise match. Both retain the 10×60 source terrain board.

### Terrain profiles

`--terrain-profile` (train, `scripts/eval_watcher.py`, `scripts/launch_lab.sh` via
`PROFILE=`) changes only how the board is built as collision geometry:

- `exact` (default): the native board, byte-identical to branch `muon` (hash-tested). The lab
  run uses it with `--stones box`: one exact box per stone, about 22.4k terrain geoms on the
  10×20 lab board. At 1024 envs a 10-iteration probe peaked at 7.3 GB and ran 18.9 s per
  iteration; long-run fit at 1024 envs is not established (the 10×60 board ran out of memory).
- `lite`: AME-2 goal-reaching recipe (encoder, critic, rewards, curricula, PPO) unchanged;
  terrain is an mjlab-native approximation, not an exact replica, so training fits a single
  consumer GPU (RTX 2080 Ti, 1024 envs). Only stones change: one 0.025 m heightfield per tile
  instead of one box per stone, with gaps and sunk stones ending in a pit 0.30 m below the
  walking surface (3.1k geoms instead of 22.4k). At 1024 envs: peak 6.4 GB, 16.3 s per
  iteration (≈ 45 h for 10,000 iterations), no contact-cap overflow. Every approximation,
  its reason and the measurements are in [TERRAIN_LITE.md](TERRAIN_LITE.md). Lite run names must contain `lite`;
  the profile is recorded in `run_metadata.json` and the W&B config.
Lab's environment count requires measurement on the RTX 2080 Ti (11 GB).
No training or GPU memory sweep has been run here.

Install only into this repository's `.venv` with `uv sync --frozen`.
MuJoCo stays at 3.11.0; mjlab and mujoco-warp use the Git pins in PORT.md.
Warp 1.12.0 and mjviser 0.0.14 avoid verified compatibility problems with newer
transitive versions; details are in [docs/parity.md](docs/parity.md).

```bash
.venv/bin/ame2-train --profile lab --print-config
OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ame2-mpl .venv/bin/ame2-train --profile lab --smoke --device cpu
OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ame2-mpl .venv/bin/python -m unittest discover -s tests -v
```

The bounded smoke uses one explicitly labelled climb-up tile and three policy
steps, with model inference and zero training updates. It does not measure the
full board. `scripts/train.py` and `scripts/play.py` expose the same entry points.
Use these local wrappers: mjlab's stock training CLI hardcodes its environment
class and cannot construct this custom terrain/environment adapter.

The mjlab registry exposes `Ame2-G1` and `Ame2-G1-Lab`, with source play configs.
Headless `ame2-play --checkpoint <path>` uses the source 50-env, 2×2 stones/.93
play preset. It deliberately retains source custom map noise despite disabled
proprioception corruption; this is not a fully clean evaluation mode. Optional
`--export outputs/teacher.pt` exports TorchScript and joint/body metadata. Source
23-joint checkpoints are incompatible; ONNX export is unsupported upstream.

Read [docs/validation.md](docs/validation.md) for evidence and limits, and
[docs/lab_run.md](docs/lab_run.md) for stage 8 requirements. Training belongs on
the lab GPU after its memory probe, not on this laptop.

GPL-3.0-only. Attribution and third-party licenses: [NOTICE](NOTICE),
[LICENSES](LICENSES). Repository rules: [AGENTS.md](AGENTS.md).
