#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
require_runtime
ensure_checkpoints

objective="${1:-diffusion}"
case "$objective" in
  diffusion)
    checkpoint="$DIFFUSION_MODEL_DIR"
    steps="${DIFFUSION_STEPS:-20}"
    ;;
  flow|flow_matching)
    objective="flow_matching"
    checkpoint="$FLOW_MODEL_DIR"
    steps="${FLOW_STEPS:-20}"
    ;;
  *)
    echo "Usage: $0 [diffusion|flow]" >&2
    exit 2
    ;;
esac

exec env MUJOCO_GL=glfw PYOPENGL_PLATFORM=glx \
  "$LEROBOT_PYTHON" "$PROJECT_DIR/evaluation/run_policy.py" \
  --objective "$objective" \
  --checkpoint "$checkpoint" \
  --output "$PROJECT_DIR/results/live-bottle-sort-$objective" \
  --episodes 1 \
  --seed "${SEED:-1000}" \
  --sampling-steps "$steps" \
  --live
