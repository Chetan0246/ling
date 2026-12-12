#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${ROOT_DIR}/vendor/llama.cpp"
BUILD_DIR="${LLAMA_DIR}/build"

mkdir -p "${ROOT_DIR}/vendor"

if [[ -d "${LLAMA_DIR}/.git" ]]; then
  echo "[1/3] Updating existing llama.cpp checkout..."
  git -C "${LLAMA_DIR}" pull --ff-only
else
  echo "[1/3] Cloning upstream llama.cpp into ${LLAMA_DIR}..."
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

echo "[2/3] Configuring and building llama.cpp (Vulkan + Native + OpenSSL)..."
cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_BUILD_RPATH="\$ORIGIN" \
  -DGGML_VULKAN=ON \
  -DGGML_NATIVE=ON \
  -DLLAMA_OPENSSL=ON

cmake --build "${BUILD_DIR}" --config Release \
  --target llama-server llama-bench llama-cli \
  -j"$(nproc)"

echo "[3/3] Verifying Vulkan device visibility..."
DEVICES_OUT="$("${BUILD_DIR}/bin/llama-cli" --list-devices 2>&1)"
echo "${DEVICES_OUT}"

if ! echo "${DEVICES_OUT}" | grep -q "Vulkan0"; then
  echo "ERROR: Vulkan0 device was not detected by llama-cli --list-devices." >&2
  exit 1
fi

echo "Build complete. Binaries available in ${BUILD_DIR}/bin"
