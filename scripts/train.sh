#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
require_runtime

mkdir -p "$PROJECT_DIR/artifacts/checkpoints"

exec "$LEROBOT_PYTHON" "$PROJECT_DIR/training/train_policies.py" \
  --output "$PROJECT_DIR/artifacts/checkpoints" \
  --steps "${TRAIN_STEPS:-2500}" \
  --batch-size "${BATCH_SIZE:-256}" \
  --dataset-size "${DATASET_SIZE:-60000}" \
  --seed "${TRAIN_SEED:-42}"
