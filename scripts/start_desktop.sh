#!/usr/bin/env bash
set -euo pipefail

LOCAL_SERVER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/start_server.sh"
if [[ -n "${LING_SERVER_SCRIPT:-}" ]]; then
  SERVER_SCRIPT="${LING_SERVER_SCRIPT}"
elif [[ -x "$LOCAL_SERVER" ]]; then
  SERVER_SCRIPT="$LOCAL_SERVER"
else
  SERVER_SCRIPT="/home/chetan/ling/scripts/start_server.sh"
fi
HEALTH_URL="http://127.0.0.1:8080/health"

# If launched from GUI (no TTY), open a Konsole window so logs and Ctrl+C work cleanly.
if [[ "${1:-}" != "--in-terminal" ]] && [[ ! -t 0 || ! -t 1 ]]; then
  if command -v konsole >/dev/null 2>&1; then
    exec konsole --title "Ling Model Server (128K)" -e bash "$0" --in-terminal
  fi
fi

IN_GUI_TERMINAL=0
if [[ "${1:-}" == "--in-terminal" ]]; then
  IN_GUI_TERMINAL=1
fi

pause_if_gui() {
  if [[ "$IN_GUI_TERMINAL" -eq 1 ]]; then
    echo ""
    read -r -p "Press Enter to close..." _ || true
  fi
}

if [[ ! -x "$SERVER_SCRIPT" ]]; then
  echo "Error: $SERVER_SCRIPT not found or not executable." >&2
  pause_if_gui
  exit 1
fi

if curl -fsS "$HEALTH_URL" >/dev/null 2>&1; then
  echo "Ling model server is already running and healthy at http://127.0.0.1:8080"
  echo "Run 'ling' in any directory to start coding."
  pause_if_gui
  exit 0
fi

echo "Starting Ling-3.0-tiny-Q4_K_M (128K context, Radeon 780M Vulkan)..."
echo "Keep this window open while using 'ling'. Press Ctrl+C to stop the model."
echo ""

set +e
"$SERVER_SCRIPT"
STATUS=$?
set -e

if [[ "$STATUS" -ne 0 ]]; then
  echo ""
  echo "Server exited with status ${STATUS}."
fi
pause_if_gui
exit "$STATUS"
