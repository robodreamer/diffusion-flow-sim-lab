#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
LEROBOT_DIR="$PROJECT_DIR/upstream-lerobot"
LEROBOT_PYTHON="$LEROBOT_DIR/.venv/bin/python"

# shellcheck source=../MODELS.env
source "$PROJECT_DIR/MODELS.env"

export HF_HOME="${HF_HOME:-$PROJECT_DIR/cache/huggingface}"
export HF_HUB_DISABLE_TELEMETRY=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

CHECKPOINT_ROOT="$PROJECT_DIR/artifacts/checkpoints/bottle_sort_events"
DIFFUSION_MODEL_DIR="$CHECKPOINT_ROOT/diffusion"
FLOW_MODEL_DIR="$CHECKPOINT_ROOT/flow_matching"

require_runtime() {
  if [[ ! -x "$LEROBOT_PYTHON" ]]; then
    echo "LeRobot runtime is missing. Run: $PROJECT_DIR/scripts/setup.sh" >&2
    exit 1
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "This example expects an NVIDIA GPU, but nvidia-smi was not found." >&2
    exit 1
  fi
}

ensure_checkpoints() {
  if [[ ! -f "$DIFFUSION_MODEL_DIR/model.safetensors" || ! -f "$FLOW_MODEL_DIR/model.safetensors" ]]; then
    echo "Local checkpoints are missing; training both objectives first."
    "$SCRIPT_DIR/train.sh"
  fi
}

new_run_dir() {
  local run_id
  run_id="$(date -u +%Y%m%dT%H%M%SZ)"
  printf '%s/results/runs/%s\n' "$PROJECT_DIR" "$run_id"
}
