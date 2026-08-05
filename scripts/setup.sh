#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
LEROBOT_DIR="$PROJECT_DIR/upstream-lerobot"
MENAGERIE_DIR="$PROJECT_DIR/upstream-menagerie"
EXPECTED_COMMIT="$(tr -d '[:space:]' < "$PROJECT_DIR/UPSTREAM_COMMIT")"
EXPECTED_MENAGERIE_COMMIT="$(tr -d '[:space:]' < "$PROJECT_DIR/MENAGERIE_COMMIT")"

for command in git uv ffmpeg nvidia-smi; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "Missing prerequisite: $command" >&2
    exit 1
  fi
done

if [[ ! -f "$LEROBOT_DIR/pyproject.toml" || ! -f "$MENAGERIE_DIR/franka_emika_panda/panda.xml" ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git -C "$PROJECT_DIR" submodule update --init --depth 1
fi

actual_menagerie_commit="$(git -C "$MENAGERIE_DIR" rev-parse HEAD)"
if [[ "$actual_menagerie_commit" != "$EXPECTED_MENAGERIE_COMMIT" ]]; then
  echo "Menagerie is at $actual_menagerie_commit; restoring pinned commit $EXPECTED_MENAGERIE_COMMIT" >&2
  git -C "$MENAGERIE_DIR" fetch --depth 1 origin "$EXPECTED_MENAGERIE_COMMIT"
  git -C "$MENAGERIE_DIR" checkout --detach "$EXPECTED_MENAGERIE_COMMIT"
fi

actual_commit="$(git -C "$LEROBOT_DIR" rev-parse HEAD)"
if [[ "$actual_commit" != "$EXPECTED_COMMIT" ]]; then
  echo "LeRobot is at $actual_commit; restoring pinned commit $EXPECTED_COMMIT" >&2
  git -C "$LEROBOT_DIR" fetch --depth 1 origin "$EXPECTED_COMMIT"
  git -C "$LEROBOT_DIR" checkout --detach "$EXPECTED_COMMIT"
fi

mkdir -p "$PROJECT_DIR/cache/models" "$PROJECT_DIR/cache/huggingface" "$PROJECT_DIR/results/runs"

uv sync \
  --directory "$LEROBOT_DIR" \
  --locked \
  --python 3.12 \
  --extra evaluation \
  --extra multi_task_dit

# LeRobot deliberately keeps raw MuJoCo out of its base dependency set. This
# example uses the official Python bindings directly and pins the wheel.
uv pip install \
  --python "$LEROBOT_DIR/.venv/bin/python" \
  'mujoco==3.4.0'

"$LEROBOT_DIR/.venv/bin/python" "$PROJECT_DIR/showcase/download_models.py"

env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PROJECT_DIR" \
  "$LEROBOT_DIR/.venv/bin/python" "$PROJECT_DIR/showcase/check_runtime.py"

echo
echo "Setup complete. Train and run both policies with:"
echo "  $PROJECT_DIR/scripts/train.sh"
echo "  $PROJECT_DIR/scripts/run_comparison.sh"
