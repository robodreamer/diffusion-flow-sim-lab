#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
LATEST_DIR="$PROJECT_DIR/results/runs/latest"
PORT="${PORT:-8086}"

if [[ ! -f "$LATEST_DIR/index.html" ]]; then
  echo "No completed comparison found. Run: $SCRIPT_DIR/run_comparison.sh" >&2
  exit 1
fi

url="http://127.0.0.1:$PORT"
echo "Serving the latest report at $url"

if [[ "${AUTO_OPEN:-1}" == "1" ]] && command -v xdg-open >/dev/null 2>&1; then
  (sleep 1; xdg-open "$url" >/dev/null 2>&1 || true) &
fi

exec python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$LATEST_DIR"
