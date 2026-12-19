#!/bin/bash
# Detached lab-profile launch (setsid/nohup; survives the launching session).
#   scripts/launch_lab.sh [RUN_NAME [EXTRA ame2-train ARGS...]]
# e.g. scripts/launch_lab.sh lab_screen --diagnostics --stop-on-diagnostics --stop-after 150
# With --diagnostics the trainer itself counts (and drops) the overflow lines (ame2_mjlab.diagnostics);
# the awk filter below stays as a backstop.
# Lab profile: 1024 envs, 5000 updates, save every 2000; stones as exact boxes (static pair
# table override, shared scan BVH; docs/parity.md); exact PPO gradient accumulation over
# 16 chunks per minibatch by default (MICRO=n to change; memory only); W&B scalars to project
# ame2-mjlab, group = run name. Resource fallback (docs/parity.md): pass
# --num-envs 512 (source 5000-update horizon retained). The backend prints one line per
# skipped hfield cell when its geom-hfield contact cap overflows; those lines (and their
# continuation line) are filtered out of the log so they cannot fill the disk. With the raised
# cap (ame2_mjlab.hfield_contacts) they should not occur; check_overflow below counts any that do.
# PROFILE=lite selects --terrain-profile lite (stones as shallow-pit hfields; docs/terrain_profiles.md) instead
# of the default exact board with stones as exact boxes; the run name must then contain "lite".
set -euo pipefail
cd "$(dirname "$0")/.."
PROFILE=${PROFILE:-exact}
case $PROFILE in
  exact) TERRAIN="--stones box" ;;
  lite) TERRAIN="--terrain-profile lite" ;;
  *) echo "PROFILE must be exact or lite" >&2; exit 2 ;;
esac
RUN=${1:-lab_baseline_$(date +%Y%m%d_%H%M%S)_$PROFILE}
shift || true
EXTRA="$*"
mkdir -p logs/ame2
LOG=logs/ame2/$RUN.log
OVERFLOW=logs/ame2/$RUN.overflow_count
setsid nohup bash -c "
  PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/ame2-train --profile lab --device cuda:0 \
    --micro-batches ${MICRO:-16} $TERRAIN --wandb-project ame2-mjlab --log-dir logs/ame2/$RUN $EXTRA < /dev/null 2>&1 \
  | awk -W interactive -v cnt=$OVERFLOW '
      /height field collision overflow/ {n++; if (n % 1000 == 1) {print n > cnt; close(cnt)}; skip=1; next}
      skip && /^ decrease the number of hfield rows\/cols/ {skip=0; next}
      {skip=0; print; fflush()}
      END {print n+0 > cnt}' > $LOG" > /dev/null 2>&1 &
sleep 5
PID=$(ps -eo pid,args | awk -v r="--log-dir logs/ame2/$RUN" '$2 ~ /python/ && index($0, r) {print $1}' | head -1)
echo "run=$RUN pid=${PID:-unknown} log=$LOG overflow_count_file=$OVERFLOW"
