#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
require_runtime
ensure_checkpoints

RUN_DIR="${1:-$(new_run_dir)}"
mkdir -p "$RUN_DIR/diffusion"

exec "$LEROBOT_PYTHON" "$PROJECT_DIR/evaluation/run_policy.py" \
  --objective diffusion \
  --checkpoint "$DIFFUSION_MODEL_DIR" \
  --output "$RUN_DIR/diffusion" \
  --episodes "${EVAL_EPISODES:-5}" \
  --seed "${SEED:-1000}" \
  --sampling-steps "${DIFFUSION_STEPS:-20}"
