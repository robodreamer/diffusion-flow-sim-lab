#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
require_runtime

mkdir -p "$CHECKPOINT_ROOT"

exec "$LEROBOT_PYTHON" "$PROJECT_DIR/training/train_policies.py" \
  --output "$CHECKPOINT_ROOT" \
  --steps "${TRAIN_STEPS:-2500}" \
  --batch-size "${BATCH_SIZE:-256}" \
  --dataset-size "${DATASET_SIZE:-60000}" \
  --seed "${TRAIN_SEED:-42}"
