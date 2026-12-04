# LFM2.5 Local Coding Agent Workspace (Fedora + AMD Radeon 780M Vulkan)

Production-ready local AI coding agent workspace tuned for an **AMD Ryzen 7 250 + Radeon 780M (`gfx1103`)** APU with **16 GB RAM (~13.7 GB usable)** running `LiquidAI/LFM2.5-24B-A2B-GGUF:QAD-Q2_K_L` via upstream `llama.cpp` (Vulkan RADV) and **Python LangChain 1.x**.

## Memory & Runtime Targets

- **Model:** `LFM2.5-24B-A2B-QAD-Q2_K_L.gguf` (~8.9–9.54 GB)
- **Context & KV Cache:** `-c 32768 -ctk q8_0 -ctv q8_0` (~10.5–11.0 GB total footprint, zero swap)
- **Kernel GTT Cap:** `ttm.pages_limit=2883584` (11 GiB)
- **Sampling & Tool Calling:** `temperature=0.1`, `top_k=50`, `repeat_penalty=1.05`, `--jinja`

## 1. Fedora GPU & Package Setup

Run the GPU setup script once (requires `sudo`):

```bash
./scripts/setup_fedora_gpu.sh
```

This checks `/sys/module/ttm/parameters/pages_limit` and, if not `2883584`, adds `ttm.pages_limit=2883584` via `grubby`, installs the Fedora Vulkan/build dependencies, and verifies `vulkaninfo --summary` detects `AMD Radeon 780M` / `RADV PHOENIX`.

If `ttm.pages_limit` was updated, **reboot Fedora** before starting `llama-server`, then verify kernel GTT allocation:

```bash
cat /sys/module/ttm/parameters/pages_limit
sudo dmesg | grep "amdgpu.*memory"
```

Expected `pages_limit`: `2883584`.

## 2. Build Upstream `llama.cpp` (Vulkan RADV)

```bash
./scripts/build_llama_cpp.sh
```

This clones/updates `vendor/llama.cpp`, builds `llama-server`, `llama-bench`, and `llama-cli` with `-DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_OPENSSL=ON`, and verifies `Vulkan0` via `llama-cli --list-devices`.

## 3. Python Environment

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .
```

## 4. Start the Inference Server

```bash
./scripts/start_server.sh
```

By default, `start_server.sh` uses `~/Downloads/LFM2.5-24B-A2B-QAD-Q2_K_L.gguf` if present (override with `LFM_MODEL_PATH=/path/to/model.gguf`) and otherwise pulls `-hf LiquidAI/LFM2.5-24B-A2B-GGUF:QAD-Q2_K_L`. It serves an OpenAI-compatible endpoint on `http://127.0.0.1:8080/v1`.

## 5. Run the Coding Agent

In a second terminal:

```bash
.venv/bin/python -m agent.main
```

CLI commands inside the agent:
- `/reset` — start a fresh conversation `thread_id`
- `/exit` — quit the CLI

## 6. Benchmark with `llama-bench`

Verify prompt processing and generation throughput on the Radeon 780M:

```bash
./vendor/llama.cpp/build/bin/llama-bench \
  -m ~/Downloads/LFM2.5-24B-A2B-QAD-Q2_K_L.gguf \
  -ngl 99 -fa 1 -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0
```

## 7. Optional: User `systemd` Service

Install and enable the user service:

```bash
mkdir -p ~/.config/systemd/user
cp systemd/lfm-llama-server.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now lfm-llama-server.service
systemctl --user status lfm-llama-server.service
```

View logs:

```bash
journalctl --user -u lfm-llama-server.service -f
```
