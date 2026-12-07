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
