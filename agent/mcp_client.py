"""Local MCP server wiring (Git, filesystem and optional Playwright) using LangChain 1.5's MCPAdapter."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import tempfile
import warnings
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool

from .local_tools import NODE, browser_shell

# Text-only LFM2.5 cannot process base64 image/audio blocks
SKIPPED_MCP_TOOL_SUFFIXES = ("read_media_file",)

# Overlapping filesystem tools dropped when --mcp-compact is enabled to save prompt tokens
COMPACT_SKIP_FS_SUFFIXES = (
    "read_file",
    "read_text_file",
    "write_file",
    "edit_file",
    "search_files",
    "list_directory",
)


def build_default_mcp_config(
    workspace_dir: Path,
    enabled_servers: set[str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Build offline stdio entries for installed MCP servers."""
    workspace = str(workspace_dir.resolve())
    servers: dict[str, dict[str, Any]] = {}
    warnings_list: list[str] = []

    if "git" in enabled_servers:
        if not (workspace_dir / ".git").exists():
            warnings_list.append("git MCP skipped: workspace is not a Git repository.")
        elif importlib.util.find_spec("mcp_server_git") is not None:
            servers["git"] = {
                "command": sys.executable,
                "args": ["-m", "mcp_server_git", "--repository", workspace],
            }
        else:
            warnings_list.append("Git MCP missing. Run scripts/install_local_tools.sh.")

    node = NODE / "node-linux-x64/bin/node"
    for name, cli in (("filesystem", "mcp-server-filesystem"), ("playwright", "playwright-mcp")):
        if name not in enabled_servers:
            continue
        entry = NODE / ".bin" / cli
        if not node.is_file() or not entry.is_file():
            warnings_list.append(f"{name} missing. Run scripts/install_local_tools.sh --browser.")
            continue
        if name == "playwright":
            shell = browser_shell()
            if not shell:
                warnings_list.append("Chromium missing. Run scripts/install_local_tools.sh --browser.")
                continue
            args = [
                "--headless",
                "--isolated",
                "--sandbox",
                "--executable-path",
                str(shell),
                "--image-responses",
                "omit",
                "--idle-timeout",
                "120000",
            ]
        else:
            args = [workspace]
        servers[name] = {"command": str(node), "args": [str(entry), *args]}
    for unknown in sorted(enabled_servers - {"git", "filesystem", "playwright"}):
        warnings_list.append(f"Unknown MCP server: {unknown}")
    return servers, warnings_list


def load_mcp_servers_config(
    workspace_dir: Path,
    enabled_servers: set[str],
    config_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Load MCP server definitions from an optional JSON file or built-in defaults."""
    if config_path is not None:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        servers = raw.get("mcpServers", raw)
        if not isinstance(servers, dict):
            raise ValueError(f"Invalid MCP config format in {config_path}")
        filtered = {k: v for k, v in servers.items() if not enabled_servers or k in enabled_servers}
        return filtered, []
    return build_default_mcp_config(workspace_dir, enabled_servers)


def _should_keep_tool(tool: BaseTool, compact_mode: bool) -> bool:
    name = tool.name.lower()
    if compact_mode and name.startswith("playwright_"):
        return name.removeprefix("playwright_") in {
            "browser_navigate",
            "browser_snapshot",
            "browser_click",
            "browser_type",
            "browser_press_key",
            "browser_console_messages",
            "browser_close",
            "browser_wait_for",
        }
    if any(name.endswith(suffix) for suffix in SKIPPED_MCP_TOOL_SUFFIXES):
        return False
    return not (
        compact_mode
        and name.startswith("filesystem_")
        and any(name.endswith(suffix) for suffix in COMPACT_SKIP_FS_SUFFIXES)
    )


def is_mutating_mcp_tool(tool: BaseTool) -> bool:
    """Gate custom and unknown MCP tools even when they advertise read-only behavior."""
    meta = getattr(tool, "metadata", None) or {}
    mcp_meta = meta.get("mcp", {}) if isinstance(meta, dict) else {}
    tool_meta = mcp_meta.get("tool", {}) if isinstance(mcp_meta, dict) else {}
    annotations = tool_meta.get("annotations", {}) if isinstance(tool_meta, dict) else {}

    if isinstance(annotations, dict) and any(
        annotations.get(k) for k in ("destructiveHint", "destructive_hint")
    ):
        return True
    return meta.get("custom_server", False) or tool.name not in {
        "git_status",
        "git_log",
        "git_diff",
        "git_diff_staged",
        "git_diff_unstaged",
        "git_show",
        "git_branch",
        "filesystem_list_directory",
        "filesystem_directory_tree",
        "filesystem_read_file",
        "filesystem_read_text_file",
        "filesystem_get_file_info",
        "filesystem_search_files",
        "filesystem_list_allowed_directories",
        "filesystem_list_directory_with_sizes",
        "filesystem_read_multiple_files",
    }


@contextlib.asynccontextmanager
async def open_mcp_tools(
    workspace_dir: Path,
    enabled_servers: set[str],
    config_path: Path | None = None,
    compact_mode: bool = False,
) -> AsyncIterator[tuple[list[BaseTool], list[str], list[str]]]:
    """Connect to configured MCP servers and yield (tools, connected_names, warnings).

    Keeps the MCPAdapter context alive across the CLI session so stdio servers
    (e.g., filesystem) stay warm instead of respawning per tool call.
    """
    if not enabled_servers:
        yield [], [], []
        return

    servers, notes = load_mcp_servers_config(workspace_dir, enabled_servers, config_path)
    if not servers:
        yield [], [], notes
        return

    with contextlib.suppress(ImportError):
        from langchain_core._api.beta_decorator import LangChainBetaWarning

        warnings.filterwarnings("ignore", category=LangChainBetaWarning)

    try:
        from langchain.mcp import MCPAdapter
    except ImportError:
        notes.append(
            "MCP disabled: install langchain[mcp] in .venv (.venv/bin/pip install 'langchain[mcp]>=1.5.0')."
        )
        yield [], [], notes
        return

    # Connect one server at a time via AsyncExitStack so one broken server never blocks the others
    connected_servers: list[str] = []
    discovered_tools: list[BaseTool] = []

    async with contextlib.AsyncExitStack() as stack:
        for server_name, server_cfg in servers.items():
            if server_name == "playwright" and config_path is None:
                output = stack.enter_context(tempfile.TemporaryDirectory(prefix="ling-playwright-"))
                server_cfg["args"].extend(["--output-dir", output])
            try:
                adapter = await stack.enter_async_context(
                    MCPAdapter({"mcpServers": {server_name: server_cfg}})
                )
                raw_tools = await adapter.list_tools()
            except Exception as exc:  # noqa: BLE001 - MCPAdapter can raise McpError, ExceptionGroup, or OSError
                notes.append(f"MCP server '{server_name}' failed to start: {exc}")
                continue

            connected_servers.append(server_name)
            for tool in raw_tools:
                if config_path is not None:
                    tool.metadata = {**(tool.metadata or {}), "custom_server": True}
                # Guarantee "{server}_{tool}" prefixing so MCP names never collide with built-ins
                if not tool.name.startswith(f"{server_name}_"):
                    tool.name = f"{server_name}_{tool.name}"
                if _should_keep_tool(tool, compact_mode=compact_mode):
                    discovered_tools.append(tool)

        yield discovered_tools, connected_servers, notes
