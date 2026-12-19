# Repository rules

- Never print or commit keys, tokens or credentials.
- Never commit data, checkpoints, logs, videos or other generated outputs (see `.gitignore`).
- Install only into this repository's `.venv` with `uv sync --frozen`. Do not upgrade MuJoCo
  or change the mjlab / mujoco-warp Git pins.
- Treat reference checkouts (ame2_minimal, IsaacLab; see `tests/source_fixtures.py`) as read
  only.
- Keep the AME-2 algorithm unchanged. Any behaviour change needs a test against the source and
  an entry in `docs/parity.md`. Resource settings (env count, board columns, micro-batches)
  are recorded as such.
- Stop processes by PID only, never by name pattern.
- Run long training on the GPU machine, not on a development laptop.
- Use no machine-specific absolute paths in code or docs; use relative paths or environment
  variables.
- This repository is GPL-3.0-only. Credit copied or adapted files in `NOTICE`.
