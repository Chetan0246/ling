#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERVER_BIN="${ROOT_DIR}/vendor/llama.cpp/build/bin/llama-server"
LOCAL_GGUF="${LFM_GGUF_PATH:-$HOME/Downloads/LFM2.5-24B-A2B-QAD-Q2_K_L.gguf}"
EXPECTED_PAGES_LIMIT=2883584

if [[ ! -x "${SERVER_BIN}" ]]; then
  echo "Error: llama-server binary not found at ${SERVER_BIN}. Run ./scripts/build_llama_cpp.sh first." >&2
  exit 1
fi

# Warn if Fedora GTT limit is below 11 GiB
if [[ -r /sys/module/ttm/parameters/pages_limit ]]; then
  CURRENT_PAGES="$(tr -d '[:space:]' < /sys/module/ttm/parameters/pages_limit)"
  if [[ "${CURRENT_PAGES}" =~ ^[0-9]+$ ]] && [[ "${CURRENT_PAGES}" -lt "${EXPECTED_PAGES_LIMIT}" ]]; then
    echo "Warning: ttm.pages_limit is ${CURRENT_PAGES} (< ${EXPECTED_PAGES_LIMIT}). Risk of Vulkan OOM." >&2
  fi
fi

# Check Fedora tuned profile (replaces powerprofilesctl)
if command -v tuned-adm >/dev/null 2>&1; then
  ACTIVE_PROFILE="$(tuned-adm active 2>/dev/null || true)"
  echo "Power profile: ${ACTIVE_PROFILE}"
  if [[ "${ACTIVE_PROFILE}" != *"throughput-performance"* ]]; then
    echo "Tip: For peak 780M bandwidth, run: sudo tuned-adm profile throughput-performance"
  fi
else
  echo "Note: tuned-adm not found; skipping power profile check."
fi

MODEL_ARGS=()
if [[ -f "${LOCAL_GGUF}" ]]; then
  echo "Using local GGUF model: ${LOCAL_GGUF}"
  MODEL_ARGS=(-m "${LOCAL_GGUF}" -a "LFM2.5-24B-A2B-QAD-Q2_K_L")
else
  echo "Local GGUF not found at ${LOCAL_GGUF}; falling back to Hugging Face download."
  MODEL_ARGS=(-hf "LiquidAI/LFM2.5-24B-A2B-GGUF:QAD-Q2_K_L")
fi

exec "${SERVER_BIN}" \
  "${MODEL_ARGS[@]}" \
  -ngl 99 \
  -fa on \
  -np 1 \
  -c 32768 \
  -b 2048 -ub 2048 \
  -ctk q8_0 -ctv q8_0 \
  --jinja \
  --no-reasoning-preserve \
  --reasoning-budget-message $'\nOkay, I have enough details to write the response.\n' \
  --cache-reuse 256 \
  --spec-type ngram-mod \
  --temp 0.1 --top-k 50 --repeat-penalty 1.05 \
  --host 127.0.0.1 --port 8080
