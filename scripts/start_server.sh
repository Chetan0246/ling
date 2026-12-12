#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN_DIR="${ROOT_DIR}/vendor/llama.cpp/build/bin"
SERVER_BIN="${BIN_DIR}/llama-server"
export LD_LIBRARY_PATH="${BIN_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
LOCAL_GGUF="${LING_GGUF_PATH:-${LFM_GGUF_PATH:-${LFM_MODEL_PATH:-$HOME/models/Ling-3.0-tiny-Q4_K_M.gguf}}}"
FALLBACK_GGUF="$HOME/Downloads/LFM2.5-24B-A2B-QAD-Q2_K_L.gguf"
MODEL_ALIAS="${LING_MODEL_NAME:-${LFM_MODEL_NAME:-Ling-3.0-tiny-Q4_K_M}}"
KV_TYPE="${LLAMA_KV_TYPE:-f16}"
CONTEXT_LEN="${LLAMA_CONTEXT:-131072}"
BATCH_SIZE="${LLAMA_BATCH:-2048}"
UBATCH_SIZE="${LLAMA_UBATCH:-512}"
THREADS="${LLAMA_THREADS:-8}"
EXPECTED_PAGES_LIMIT=2883584

if [[ ! -x "${SERVER_BIN}" ]]; then
  echo "Error: llama-server binary not found at ${SERVER_BIN}. Run ./scripts/build_llama_cpp.sh first." >&2
  exit 1
fi

# The APU shares system memory. Serialize launches even across different ports.
# The inherited descriptor holds the lock until llama-server exits.
if [[ "${LING_ALLOW_MULTIPLE_SERVERS:-0}" != 1 ]]; then
  exec 9<"${ROOT_DIR}"
  if ! flock -n 9; then
    echo "Ling already has a server running or starting. Reuse it instead of loading another model." >&2
    exit 0
  fi
  # Also catch an instance launched manually or before the lock was installed.
  for pid in $(pgrep -u "$UID" -x llama-server || true); do
    if [[ "/proc/$pid/exe" -ef "$SERVER_BIN" ]]; then
      echo "Ling server PID $pid already running. Reuse it instead of loading another model." >&2
      exit 0
    fi
  done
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
  echo "Using local GGUF model: ${LOCAL_GGUF} (alias: ${MODEL_ALIAS})"
  MODEL_ARGS=(-m "${LOCAL_GGUF}" -a "${MODEL_ALIAS}")
elif [[ -z "${LFM_GGUF_PATH:-}" && -z "${LFM_MODEL_PATH:-}" && -f "${FALLBACK_GGUF}" ]]; then
  echo "Primary model not found; falling back to ${FALLBACK_GGUF}"
  MODEL_ARGS=(-m "${FALLBACK_GGUF}" -a "${LFM_MODEL_NAME:-LFM2.5-24B-A2B-QAD-Q2_K_L}")
else
  echo "Local GGUF not found at ${LOCAL_GGUF}; falling back to Hugging Face download."
  MODEL_ARGS=(-hf "inclusionAI/Ling-3.0-tiny-GGUF:Q4_K_M" -a "${MODEL_ALIAS}")
fi

EXTRA_ARGS=()
if [[ -n "${LLAMA_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=(${LLAMA_EXTRA_ARGS})
fi

# Radeon 780M Vulkan RADV tuning: lossless f16 KV avoids ~40% q8_0 dequant prefill penalty.
exec "${SERVER_BIN}" \
  "${MODEL_ARGS[@]}" \
  -ngl 99 \
  -fa on \
  -np 1 \
  -kvu \
  -c "${CONTEXT_LEN}" \
  -b "${BATCH_SIZE}" -ub "${UBATCH_SIZE}" \
  --threads "${THREADS}" -tb "${THREADS}" \
  -ctk "${KV_TYPE}" -ctv "${KV_TYPE}" \
  --jinja \
  --no-reasoning-preserve \
  --cache-prompt \
  --cache-reuse 64 \
  --no-webui \
  --temp 0.1 --top-k 50 --repeat-penalty 1.05 \
  --host 127.0.0.1 --port 8080 \
  "${EXTRA_ARGS[@]}"
