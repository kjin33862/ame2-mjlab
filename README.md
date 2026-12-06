# AME-2 on mjlab

Porting the AME-2 `Ame2-G1` goal-reaching teacher to
mjlab's 29-joint G1. No AMP or motion data.

The verified inventory, robot differences, implementation files, and unresolved
parity questions are in [PORT.md](PORT.md). Repository rules are in
[AGENTS.md](AGENTS.md). This step contains no environment or training implementation;
no tasks or training entry points are registered yet.

mjlab is pinned to `898a700514f8d3c92146ec158190e6f2e4d8c11a`, matching
`~/ame_mjlab_sgs`'s `mine/condamp-h-goal` lock. Dependency versions are frozen in `uv.lock`; install only into this repository’s
`.venv` with `uv sync --frozen`. MuJoCo remains pinned to `3.11.0`.
Stage evidence is recorded in [PROGRESS.md](PROGRESS.md); inherited API details
are in [docs/parity.md](docs/parity.md).

Training will run later on the lab RTX 2080 Ti (11 GB). No long laptop training.

GPL-3.0-only. AME-2 attribution and third-party notices: [NOTICE](NOTICE).
