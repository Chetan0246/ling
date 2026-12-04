"""Local MCP server wiring (git + filesystem) using LangChain 1.5's MCPAdapter."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import shutil
import sys
import warnings
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool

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

# Fallback patterns for mutating MCP tools if a server omits ToolAnnotations
MUTATING_TOOL_KEYWORDS = (
    "commit",
    "git_add",
    "git_reset",
    "checkout",
    "create_branch",
    "merge",
    "rebase",
    "cherry_pick",
    "stash",
    "push",
    "pull",
    "apply",
    "write_file",
    "edit_file",
    "append_file",
    "move_file",
    "copy_file",
    "create_directory",
    "delete",
    "remove",
)


def build_default_mcp_config(
    workspace_dir: Path,
    enabled_servers: set[str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Build stdio MCPServer entries for local git and filesystem servers."""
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
        elif shutil.which("uvx"):
            servers["git"] = {
                "command": "uvx",
                "args": ["mcp-server-git", "--repository", workspace],
            }
        else:
            warnings_list.append(
                "git MCP skipped: install mcp-server-git in .venv or install uvx."
            )

    if "filesystem" in enabled_servers:
        npx_bin = shutil.which("npx")
        if npx_bin:
            servers["filesystem"] = {
                "command": npx_bin,
                "args": ["-y", "@modelcontextprotocol/server-filesystem", workspace],
            }
        else:
            warnings_list.append(
                "filesystem MCP skipped: npx not found (run: sudo dnf install -y nodejs)."
            )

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
    if any(name.endswith(suffix) for suffix in SKIPPED_MCP_TOOL_SUFFIXES):
        return False
    return not (
        compact_mode
        and name.startswith("filesystem_")
        and any(name.endswith(suffix) for suffix in COMPACT_SKIP_FS_SUFFIXES)
    )


def is_mutating_mcp_tool(tool: BaseTool) -> bool:
    """Detect mutating MCP tools from MCP annotations or tool name heuristics."""
    meta = getattr(tool, "metadata", None) or {}
    mcp_meta = meta.get("mcp", {}) if isinstance(meta, dict) else {}
    tool_meta = mcp_meta.get("tool", {}) if isinstance(mcp_meta, dict) else {}
    annotations = tool_meta.get("annotations", {}) if isinstance(tool_meta, dict) else {}

    if isinstance(annotations, dict):
        if annotations.get("destructiveHint") or annotations.get("destructive_hint"):
            return True
        if annotations.get("readOnlyHint") is True or annotations.get("read_only_hint") is True:
            return False

    name = tool.name.lower()
    return any(keyword in name for keyword in MUTATING_TOOL_KEYWORDS)


@contextlib.asynccontextmanager
async def open_mcp_tools(
    workspace_dir: Path,
    enabled_servers: set[str],
    config_path: Path | None = None,
    compact_mode: bool = False,
) -> AsyncIterator[tuple[list[BaseTool], list[str], list[str]]]:
    """Connect to configured MCP servers and yield (tools, connected_names, warnings).

    Keeps the MCPAdapter context alive across the CLI session so stdio servers
    (e.g., npx filesystem) stay warm instead of respawning per tool call.
    """
    if not enabled_servers and config_path is None:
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
                # Guarantee "{server}_{tool}" prefixing so MCP names never collide with built-ins
                if not tool.name.startswith(f"{server_name}_"):
                    tool.name = f"{server_name}_{tool.name}"
                if _should_keep_tool(tool, compact_mode=compact_mode):
                    discovered_tools.append(tool)

        yield discovered_tools, connected_servers, notes
