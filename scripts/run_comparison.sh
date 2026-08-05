#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
require_runtime
ensure_checkpoints

RUN_DIR="${RUN_DIR:-$(new_run_dir)}"
mkdir -p "$RUN_DIR"

"$SCRIPT_DIR/run_diffusion.sh" "$RUN_DIR"
"$SCRIPT_DIR/run_flow.sh" "$RUN_DIR"
"$LEROBOT_PYTHON" "$PROJECT_DIR/showcase/generate_dashboard.py" --run-dir "$RUN_DIR"

run_name="$(basename -- "$RUN_DIR")"
ln -sfn "$run_name" "$PROJECT_DIR/results/runs/latest"

echo
echo "Comparison complete: $RUN_DIR"
echo "Open the visual report with: $SCRIPT_DIR/serve_latest.sh"
