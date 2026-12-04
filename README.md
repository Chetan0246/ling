# LFM2.5 Local Coding Agent Workspace (Fedora + AMD Radeon 780M Vulkan)

Local AI coding agent workspace tuned for an **AMD Ryzen 7 250 + Radeon 780M (`gfx1103`)** APU with **16 GB RAM (~13.7 GB usable, single-channel 1×16 GiB DDR5-5600)** running `LiquidAI/LFM2.5-24B-A2B-GGUF:QAD-Q2_K_L` via upstream `llama.cpp` (Vulkan RADV) and **Python LangChain 1.5**.

## Hardware & Engine Stack

- **Model:** `LFM2.5-24B-A2B-QAD-Q2_K_L.gguf` (~8.9–9.54 GB)
- **Inference Engine:** Upstream `llama.cpp` (`llama-server`) built with `-DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_OPENSSL=ON` (`41/41` layers offloaded to `Vulkan0`)
- **Context & KV Cache:** `-c 32768 -ctk q8_0 -ctv q8_0 --no-reasoning-preserve --cache-reuse 256 --spec-type ngram-mod` (~10.5–11.0 GB total RAM, zero swap)
- **Kernel & Power Tuning:** `ttm.pages_limit=2883584` (11 GiB GTT cap), Fedora `tuned-adm` `throughput-performance` profile
- **Sampling & Tool Calling:** `temperature=0.1`, `top_k=50`, `repeat_penalty=1.05`, `--jinja`
- **Single-Channel DDR5-5600 Baseline:** ~460–468 tok/s prompt eval, ~21–23 tok/s decode (up to ~32 tok/s on `ngram-mod` bursts)

## 1. Fedora GPU & Package Setup

Run once (requires `sudo`):

```bash
./scripts/setup_fedora_gpu.sh
```

This checks `/sys/module/ttm/parameters/pages_limit` and, if not `2883584`, adds `ttm.pages_limit=2883584` via `grubby`, installs Fedora Vulkan/build packages, and verifies `vulkaninfo --summary` detects `AMD Radeon 780M` / `RADV PHOENIX`. Also ensure `ripgrep` (`rg`) and `nodejs` (`npx` for filesystem MCP) are installed if not already present.

If `ttm.pages_limit` was updated, **reboot Fedora** before starting `llama-server`, then verify:

```bash
cat /sys/module/ttm/parameters/pages_limit
sudo dmesg | grep "amdgpu.*memory"
tuned-adm active
```

## 2. Build Upstream `llama.cpp` (Vulkan RADV)

```bash
./scripts/build_llama_cpp.sh
```

Clones/updates `vendor/llama.cpp`, builds `llama-server`, `llama-bench`, and `llama-cli`, and verifies `Vulkan0`.

## 3. Python Environment

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .
```

## 4. Inference Server (`systemd` On-Demand or Direct)

The unit file [systemd/lfm-llama-server.service](systemd/lfm-llama-server.service) is installed to `~/.config/systemd/user/lfm-llama-server.service` **disabled at boot** so ~10.5 GB of RAM is not reserved until needed:

```bash
systemctl --user start lfm-llama-server.service
systemctl --user status lfm-llama-server.service
journalctl --user -u lfm-llama-server.service -f
systemctl --user stop lfm-llama-server.service
```

To run interactively without `systemd`:

```bash
./scripts/start_server.sh
```

`start_server.sh` uses `~/Downloads/LFM2.5-24B-A2B-QAD-Q2_K_L.gguf` if present (override with `LFM_MODEL_PATH` / `LFM_GGUF_PATH`) and falls back to `-hf LiquidAI/LFM2.5-24B-A2B-GGUF:QAD-Q2_K_L`.

## 5. Run the Coding Agent (Global `lfm-agent` CLI)

Install the editable console scripts and symlink them into `~/.local/bin`:

```bash
uv pip install --python .venv/bin/python --no-deps -e .
mkdir -p ~/.local/bin
ln -sf /home/chetan/lfm-coding-agent/.venv/bin/lfm-agent ~/.local/bin/lfm-agent
ln -sf /home/chetan/lfm-coding-agent/.venv/bin/lfm-benchmark ~/.local/bin/lfm-benchmark
```

Run from any directory (Git root is auto-detected from the current working directory; outside Git repos, `git` MCP is skipped cleanly and `filesystem` + built-in tools stay active):

```bash
lfm-agent
lfm-agent -c
lfm-agent -w /path/to/repo
```

### CLI Flags
- `-w`, `--workspace DIR` — workspace root directory (default: auto-detect Git root via `git rev-parse --show-toplevel`, falling back to cwd)
- `-t`, `--thread ID` — open or resume a specific SQLite thread ID
- `-c`, `--continue` — resume the most recently saved thread from the workspace's SQLite database
- `--db PATH` — override the `AsyncSqliteSaver` database path (default: `$XDG_STATE_HOME/lfm-agent/repos/<slug>-<sha256[:10]>/checkpoints.sqlite`, usually under `~/.local/state/lfm-agent/repos/`, or `LFM_CHECKPOINT_DB`)
- `--mcp SERVERS` — comma-separated MCP servers (`git,filesystem` by default; `none` to disable)
- `--mcp-config PATH` — path to a custom `mcpServers` JSON file
- `--mcp-full` — expose all filesystem MCP tools instead of the default compact MCP mode (compact mode omits overlapping filesystem tools to save ~1K prompt tokens and keep routing on built-in `read_file`/`edit_file`/`write_file`)
- `--plan` — start in read-only plan mode (mutating tools excluded)

### REPL Commands
- `/plan` — toggle between `edit` and `plan (read-only)` modes while sharing the same SQLite thread
- `/compact [focus]` — manually summarize older messages and rewrite the SQLite checkpoint
- `/context` — inspect approximate token count vs. the `32,768` window and thresholds
- `/tools` — list active built-in and MCP tools with HITL gate status
- `/threads` — list saved SQLite threads
- `/resume ID` — switch active SQLite thread mid-session
- `/delete ID` — delete a saved thread from SQLite
- `/reset` — start a fresh thread
- `/exit` — quit the CLI

## 6. Safety, HITL Approval, Telemetry & 32K Context Guard

- **HITL Approval & Boundary Warnings (`HumanInTheLoopMiddleware`):** In default compact MCP mode, **11 mutating tools** require interactive approval (`edit_file`, `write_file`, `run_shell`, `filesystem_create_directory`, `filesystem_move_file`, `git_add`, `git_checkout`, `git_commit`, `git_create_branch`, `git_merge`, `git_reset`). `write_file`, `filesystem_write_file`, and `edit_file` render color-coded unified diffs against the file on disk (plus pre-approval warnings for missing files or multi-match edits) before asking to approve or reject; `run_shell` supports approve, edit, or reject. File/directory/move targets resolving outside `workspace_dir` trigger a bold red `OUTSIDE WORKSPACE` warning and red panel border.
- **Repository `AGENTS.md` Auto-Loading:** If `AGENTS.md` exists at the detected workspace root, up to `2,000` characters are automatically appended to the system prompt (shown in the startup banner).
- **Live Per-Turn Telemetry Footer:** Every assistant turn prints wire-level `llama-server` prefill (`pp`), decode (`tg`), KV prefix reuse (`kv reuse`), and context occupancy (`ctx`) via [agent/telemetry.py](agent/telemetry.py).
- **Two-Stage 32K Context Protection:**
  1. `ContextEditingMiddleware` (`ClearToolUsesEdit`) prunes older `ToolMessage` payloads at `16,000` tokens (`clear_at_least=4000`, `keep=4`) with zero extra LLM calls.
  2. `SummarizationMiddleware` compacts older turns in SQLite at `22,000` tokens (keeping `6,000` tokens) using a dedicated `summary_llm` capped at `max_tokens=2048` and `512` thinking tokens (`LFM_SUMMARY_THINKING_BUDGET=512`), normalizing Unicode hyphens to ASCII.

## 7. Benchmark Suite (`agent.benchmark`)

Run the isolated sandbox evaluation suite:

```bash
.venv/bin/python -m agent.benchmark --mcp-compact --output eval_results/compact_mcp_v3.json
```

### Final v3 Benchmark Results

| Suite | Tasks Passed | Peak Server Prompt | Avg Prefill | Avg Decode | Avg KV Reuse | Compaction (`multiturn_context_compact`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Compact MCP** (`compact_mcp_v3.json`) | **5 / 5 PASS** | 12,487 tok | 352.4 tok/s | 23.7 tok/s | 67.7% | `5,496 -> 2,638` tok (`50.4s`), recalled both secrets |
| **No MCP** (`no_mcp_v3.json`) | **2 / 3 PASS**\* | 9,783 tok | 320.9 tok/s | 21.2 tok/s | 53.7% | `5,435 -> 2,644` tok (`55.4s`), recalled both secrets |

\*In `no_mcp_v3.json`, `builtin_inspect` proactively patched `src/pricing.py` on disk in the shared sandbox, so `builtin_edit_shell_hitl` saw the fix already applied and only ran `unittest` via `run_shell` (`unit_tests_pass_on_disk: True`, `hitl_gated_edit_file: False`). Running `builtin_edit_shell_hitl` standalone in `edit_routing_check.json` passed **1 / 1** (`edit_file` + `run_shell` both HITL-gated, `24.0s`).
