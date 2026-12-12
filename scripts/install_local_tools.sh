#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv pip install --python .venv/bin/python -e .
npm ci --prefix local-tools --ignore-scripts --no-fund
if [[ "${1:-}" == "--browser" ]]; then
    export PLAYWRIGHT_BROWSERS_PATH="$PWD/local-tools/.browsers"
    local-tools/node_modules/node-linux-x64/bin/node local-tools/node_modules/.bin/playwright install chromium --only-shell
fi
