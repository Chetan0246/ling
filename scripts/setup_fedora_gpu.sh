#!/usr/bin/env bash
set -euo pipefail

TARGET_PAGES_LIMIT="2883584"
TTM_PARAM="/sys/module/ttm/parameters/pages_limit"
REBOOT_REQUIRED=0

echo "[1/3] Checking kernel TTM pages_limit..."
if [[ -r "$TTM_PARAM" ]]; then
  CURRENT_LIMIT="$(cat "$TTM_PARAM" | tr -d '[:space:]')"
else
  CURRENT_LIMIT="unknown"
fi

if [[ "$CURRENT_LIMIT" != "$TARGET_PAGES_LIMIT" ]]; then
  echo "Current ttm.pages_limit is '${CURRENT_LIMIT}' (expected '${TARGET_PAGES_LIMIT}' for 11 GiB GTT cap)."
  echo "Updating kernel boot arguments via grubby (requires sudo)..."
  sudo grubby --update-kernel=ALL --args="ttm.pages_limit=${TARGET_PAGES_LIMIT}"
  REBOOT_REQUIRED=1
else
  echo "ttm.pages_limit is already ${TARGET_PAGES_LIMIT} (11 GiB GTT cap)."
fi

echo "[2/3] Installing required Fedora build and Vulkan packages (requires sudo)..."
sudo dnf install -y \
  git \
  cmake \
  ninja-build \
  gcc-c++ \
  mesa-vulkan-drivers \
  vulkan-tools \
  vulkan-headers \
  vulkan-loader-devel \
  glslc \
  spirv-headers-devel \
  openssl-devel \
  libcurl-devel

echo "[3/3] Verifying Vulkan RADV detection..."
VULKAN_SUMMARY="$(vulkaninfo --summary 2>&1 || true)"
if echo "$VULKAN_SUMMARY" | grep -qE "RADV PHOENIX|AMD Radeon 780M"; then
  echo "Detected AMD Radeon 780M / RADV PHOENIX:"
  echo "$VULKAN_SUMMARY" | grep -E "deviceName|driverName|driverInfo" || true
else
  echo "ERROR: Could not detect 'RADV PHOENIX' or 'AMD Radeon 780M' in vulkaninfo --summary." >&2
  echo "$VULKAN_SUMMARY" >&2
  exit 1
fi

if [[ "$REBOOT_REQUIRED" -eq 1 ]]; then
  echo ""
  echo "========================================================================"
  echo "WARNING: REBOOT REQUIRED before starting llama-server!"
  echo "ttm.pages_limit=${TARGET_PAGES_LIMIT} was added to kernel boot args,"
  echo "but the running kernel still has pages_limit=${CURRENT_LIMIT}."
  echo "Reboot Fedora, then verify with: cat ${TTM_PARAM}"
  echo "========================================================================"
fi
