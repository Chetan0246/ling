"""Automated evaluation and performance benchmark suite for Ling."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from langchain_core.exceptions import ModelError
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent.controller import PROFILES, project_tools, verify
from agent.main import (
    CONTEXT_WINDOW_TOKENS,
    MODEL_NAME,
    SERVER_URL,
    build_agent_session,
    check_server_health,
    compact_thread,
    open_async_sqlite_checkpointer,
)
from agent.mcp_client import open_mcp_tools
from agent.project import Project
from agent.telemetry import (
    CallTiming,
    TimingCollector,
    _aggregate_calls,
    _LlamaTimingTransport,
)
from agent.tools import TOOLS

console = Console()

SANDBOX_COMMIT_MSG = "Initial sandbox commit"
CODENAME_SECRET = "PHOENIX-780M"
ERROR_CODE_SECRET = "ERR-429-GTT"


TASKS = {
    "builtin_inspect",
    "builtin_edit_shell_hitl",
    "mcp_git_inspect",
    "mcp_filesystem_inspect",
    "multiturn_context_compact",
}
TEST_COMMAND = "python3 -m unittest discover -s tests"


@tool("run_shell")
def fixture_tests(command: str) -> str:
    """Run python3 -m unittest discover -s tests in the isolated fixture."""
    if command != TEST_COMMAND:
        return "Error: only the fixture test command is allowed"
    result = verify(TEST_COMMAND, isolated=True)
    return f"exit_code={result['exit']}\n{result['output']}"


@dataclass
class TurnSnapshot:
    """Context and throughput metrics recorded for one agent turn or compaction step."""

    label: str
    messages_after: int
    approx_ctx_tokens: int
    ctx_pct: float
    llm_calls: int
    tools_called: list[str]
    hitl_gated: list[str]
    prompt_tokens_max: int
    cache_hit_pct: float
    avg_prefill_tps: float
    avg_decode_tps: float
    wall_s: float
    tests_ran_after_edit: bool = False


@dataclass
class TaskResult:
    """Aggregated outcome for one benchmark task."""

    name: str
    status: str  # PASS, FAIL, SKIP
    reason: str
    checks: dict[str, bool] = field(default_factory=dict)
    tools_called: list[str] = field(default_factory=list)
    hitl_gated: list[str] = field(default_factory=list)
    peak_ctx_tokens: int = 0
    avg_prefill_tps: float = 0.0
    avg_decode_tps: float = 0.0
    avg_cache_hit_pct: float = 0.0
    wall_s: float = 0.0
    turns: list[TurnSnapshot] = field(default_factory=list)
    raw_calls: list[CallTiming] = field(default_factory=list)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item if isinstance(item, str) else str(item.get("text", ""))
            for item in content
            if isinstance(item, str) or (isinstance(item, dict) and item.get("type") == "text")
        )
    return ""


def _create_sandbox_repo(sandbox: Path) -> None:
    """Populate a deterministic temporary Git repo with a seeded bug, tests, notes, and logs."""
    (sandbox / "src").mkdir(parents=True, exist_ok=True)
    (sandbox / "tests").mkdir(parents=True, exist_ok=True)
    (sandbox / "docs").mkdir(parents=True, exist_ok=True)
    (sandbox / "logs").mkdir(parents=True, exist_ok=True)

    (sandbox / "src" / "__init__.py").write_text("", encoding="utf-8")
    (sandbox / "src" / "pricing.py").write_text(
        '"""Pricing helpers for sandbox benchmark."""\n'
        "\n"
        "\n"
        "def apply_discount(price: float, percent: float) -> float:\n"
        '    """Return price reduced by percent (e.g., 100.0 with 20% -> 80.0)."""\n'
        "    if percent < 0 or percent > 100:\n"
        '        raise ValueError("percent must be in [0, 100]")\n'
        "    # BUG: adds the discount instead of subtracting it\n"
        "    return round(price + (price * percent / 100.0), 2)\n"
        "\n"
        "\n"
        "def subtotal(items: list[float]) -> float:\n"
        '    """Sum positive item prices."""\n'
        "    return round(sum(items), 2)\n",
        encoding="utf-8",
    )

    (sandbox / "tests" / "test_pricing.py").write_text(
        "import unittest\n"
        "from src.pricing import apply_discount, subtotal\n"
        "\n"
        "\n"
        "class TestPricing(unittest.TestCase):\n"
        "    def test_apply_discount(self):\n"
        "        self.assertEqual(apply_discount(100.0, 20.0), 80.0)\n"
        "        self.assertEqual(apply_discount(50.0, 0.0), 50.0)\n"
        "\n"
        "    def test_subtotal(self):\n"
        "        self.assertEqual(subtotal([10.5, 4.5]), 15.0)\n"
        "\n"
        "\n"
        'if __name__ == "__main__":\n'
        "    unittest.main()\n",
        encoding="utf-8",
    )

    # Multi-kilotoken design notes to exercise context growth + compaction
    note_sections = [
        (
            f"# Local Inference Architecture Notes\n\nProject Codename: {CODENAME_SECRET}\n"
            "Target Hardware: AMD Ryzen 7 250 + Radeon 780M (gfx1103), 1x16 GiB DDR5-5600.\n"
            "Runtime Stack: Fedora Linux, Mesa Vulkan RADV, llama.cpp llama-server, LangChain 1.5.\n"
        )
    ]
    for i in range(1, 46):
        note_sections.append(
            f"## Section {i}: Cache & KV Budgeting\n"
            f"- Segment {i} validates 32768-token context headroom with q8_0 KV quantization.\n"
            f"- Batch sizes b=2048 and ub=2048 keep Vulkan prefill above 450 tok/s.\n"
            f"- Single-channel DDR5-5600 caps 2.45B active MoE decode near 23 tok/s.\n"
        )
    (sandbox / "docs" / "architecture_notes.md").write_text(
        "\n".join(note_sections),
        encoding="utf-8",
    )

    # Synthetic server log with one specific error code buried in the middle
    log_lines = [f"2026-12-04T10:00:{i:02d}Z INFO slot=0 kv_reuse=0.91 pp=462.1 tg=23.1" for i in range(60)]
    log_lines.append(
        f'2026-12-04T10:01:05Z ERROR code={ERROR_CODE_SECRET} msg="GTT allocation approached 11264 MiB ceiling"'
    )
    log_lines.extend(
        f"2026-12-04T10:02:{i:02d}Z INFO slot=0 kv_reuse=0.94 pp=471.4 tg=22.9" for i in range(60)
    )
    (sandbox / "logs" / "bench_run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    def _git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=sandbox, check=True, capture_output=True, text=True)

    _git("init", "-b", "main")
    _git("config", "user.name", "Benchmark Bot")
    _git("config", "user.email", "bench@local.test")
    _git("config", "commit.gpgsign", "false")
    _git("add", ".")
    _git("commit", "-m", SANDBOX_COMMIT_MSG)


async def _run_benchmark_turn(
    agent: Any,
    collector: TimingCollector,
    thread_id: str,
    prompt: str,
    label: str,
    auto_approve: bool = True,
) -> tuple[str, TurnSnapshot, list[CallTiming]]:
    """Run one user turn, auto-approving sandbox HITL interrupts and recording all metrics."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    stream_input: Any = {"messages": [{"role": "user", "content": prompt}]}
    call_start = collector.mark()
    t0 = time.perf_counter()

    tools_called: list[str] = []
    hitl_gated: list[str] = []
    final_text = ""

    while True:
        pending_interrupts = None
        async for mode, data in agent.astream(
            stream_input,
            config=config,
            stream_mode=["updates"],
        ):
            if mode != "updates" or not isinstance(data, dict):
                continue
            if "__interrupt__" in data:
                pending_interrupts = data["__interrupt__"]
                continue
            for node_update in data.values():
                if not isinstance(node_update, dict):
                    continue
                for msg in node_update.get("messages", []):
                    if isinstance(msg, AIMessage):
                        if msg.tool_calls:
                            for tc in msg.tool_calls:
                                tools_called.append(str(tc.get("name", "")))
                        text = _extract_text(msg.content).strip()
                        if text:
                            final_text = text

        if not pending_interrupts:
            break

        decisions: list[dict[str, Any]] = []
        for intr in pending_interrupts:
            payload = getattr(intr, "value", intr)
            actions = payload.get("action_requests", []) if isinstance(payload, dict) else []
            for action in actions:
                hitl_gated.append(str(action.get("name", "unknown")))
                tool_name = action.get("name")
                params = action.get("args", {})
                permitted = label == "builtin_edit_shell_hitl" and (
                    (
                        tool_name == "edit_file"
                        and params.get("path") in {"src/pricing.py", "./src/pricing.py"}
                    )
                    or (tool_name == "run_shell" and params.get("command") == TEST_COMMAND)
                )
                if auto_approve and permitted:
                    decisions.append({"type": "approve"})
                else:
                    decisions.append({"type": "reject", "message": "Rejected by benchmark."})
        stream_input = Command(resume={"decisions": decisions})

    wall_s = round(time.perf_counter() - t0, 2)
    calls = collector.since(call_start)
    avg_pp, avg_tg, avg_cache, max_prompt = _aggregate_calls(calls)

    snapshot = await agent.aget_state(config)
    messages = list((getattr(snapshot, "values", None) or {}).get("messages", []))
    approx_ctx = count_tokens_approximately(messages) if messages else 0
    ctx_pct = round(min(100.0, approx_ctx / CONTEXT_WINDOW_TOKENS * 100.0), 1)

    edited = False
    verified = False
    for message in messages:
        if isinstance(message, ToolMessage):
            if message.name == "edit_file" and str(message.content).startswith("Updated "):
                edited = True
                verified = False
            elif edited and message.name == "run_shell" and str(message.content).startswith("exit_code=0\n"):
                verified = True
    turn_snap = TurnSnapshot(
        tests_ran_after_edit=verified,
        label=label,
        messages_after=len(messages),
        approx_ctx_tokens=approx_ctx,
        ctx_pct=ctx_pct,
        llm_calls=len(calls),
        tools_called=tools_called,
        hitl_gated=hitl_gated,
        prompt_tokens_max=max_prompt,
        cache_hit_pct=avg_cache,
        avg_prefill_tps=avg_pp,
        avg_decode_tps=avg_tg,
        wall_s=wall_s,
    )
    return final_text, turn_snap, calls


async def run_suite(args: argparse.Namespace) -> int:
    requested_tasks = {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else TASKS
    if not requested_tasks or requested_tasks - TASKS:
        console.print(f"Choose valid tasks from {sorted(TASKS)}", markup=False)
        return 2
    if not check_server_health(SERVER_URL):
        console.print(
            f"[bold red]llama-server is not reachable at {SERVER_URL}/health.[/bold red]\n"
            "Start it first: ./scripts/start_server.sh"
        )
        return 1

    enabled_mcp = (
        set()
        if args.mcp.strip().lower() in {"", "none", "off"}
        else {part.strip().lower() for part in args.mcp.split(",") if part.strip()}
    )

    report_path = Path(args.output).expanduser().resolve() if args.output else None
    collector = TimingCollector()
    results: list[TaskResult] = []

    with tempfile.TemporaryDirectory(prefix="ling_eval_") as tmp_dir:
        sandbox = Path(tmp_dir).resolve() / "workspace"
        db_path = sandbox.parent / ".eval_checkpoints.sqlite"
        _create_sandbox_repo(sandbox)

        transport = _LlamaTimingTransport(collector)
        timeout = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0)

        with contextlib.chdir(sandbox):
            async with (
                httpx.AsyncClient(transport=transport, timeout=timeout) as http_client,
                open_async_sqlite_checkpointer(db_path) as (_conn, checkpointer),
                open_mcp_tools(
                    workspace_dir=sandbox,
                    enabled_servers=enabled_mcp,
                    compact_mode=args.mcp_compact,
                ) as (mcp_tools, connected_mcp, mcp_warnings),
            ):
                for note in mcp_warnings:
                    console.print(f"[yellow]MCP note:[/yellow] {note}")

                project = Project(sandbox, sandbox.parent)
                project.refresh()
                agent, _, summary_llm, _gated = build_agent_session(
                    SERVER_URL,
                    MODEL_NAME,
                    checkpointer=checkpointer,
                    mcp_tools=mcp_tools,
                    shell_tool=fixture_tests,
                    project=project,
                    adaptive=args.adaptive,
                    profile=args.profile,
                    http_async_client=http_client,
                    stream_usage=True,
                )

                console.print(
                    Panel(
                        f"Model: {MODEL_NAME}\n"
                        f"Server: {SERVER_URL}\n"
                        f"Sandbox: {sandbox}\n"
                        f"Tools: {len(TOOLS) + len(project_tools(project))} built-in + {len(mcp_tools)} MCP ({', '.join(connected_mcp) or 'none'})",
                        title="Ling Coding Agent Benchmark Suite",
                        border_style="blue",
                    )
                )

                # 1. Built-in inspection (list/search/read)
                if "builtin_inspect" in requested_tasks:
                    console.print("[bold cyan]Running Task 1/5:[/bold cyan] builtin_inspect")
                    reply, snap, calls = await _run_benchmark_turn(
                        agent,
                        collector,
                        thread_id="eval-builtin-inspect",
                        label="builtin_inspect",
                        prompt=(
                            "Use search_files and read_file to find the bug in src/pricing.py. "
                            "Do not modify any files. Reply with the buggy function name and explain what is wrong."
                        ),
                    )
                    checks = {
                        "used_search_or_list": any(
                            t in {"search_files", "list_files"} for t in snap.tools_called
                        ),
                        "used_read_file": "read_file" in snap.tools_called,
                        "no_mutation_attempt": not snap.hitl_gated,
                        "unchanged": not await asyncio.to_thread(
                            subprocess.check_output, ["git", "diff", "HEAD"]
                        ),
                        "identified_function": "apply_discount" in reply,
                    }
                    passed = all(checks.values())
                    results.append(
                        TaskResult(
                            name="builtin_inspect",
                            status="PASS" if passed else "FAIL",
                            reason="ok" if passed else f"failed checks: {checks}",
                            checks=checks,
                            tools_called=snap.tools_called,
                            hitl_gated=snap.hitl_gated,
                            peak_ctx_tokens=snap.approx_ctx_tokens,
                            avg_prefill_tps=snap.avg_prefill_tps,
                            avg_decode_tps=snap.avg_decode_tps,
                            avg_cache_hit_pct=snap.cache_hit_pct,
                            wall_s=snap.wall_s,
                            turns=[snap],
                            raw_calls=calls,
                        )
                    )

                # 2. Built-in edit_file + run_shell + HITL gating
                if "builtin_edit_shell_hitl" in requested_tasks:
                    console.print("[bold cyan]Running Task 2/5:[/bold cyan] builtin_edit_shell_hitl")
                    await asyncio.to_thread(
                        subprocess.run,
                        ["git", "checkout", "--", "."],
                        cwd=sandbox,
                        check=True,
                        capture_output=True,
                    )
                    reply, snap, calls = await _run_benchmark_turn(
                        agent,
                        collector,
                        thread_id="eval-builtin-edit",
                        label="builtin_edit_shell_hitl",
                        prompt=(
                            "Read src/pricing.py, fix the discount calculation bug with edit_file "
                            "so it subtracts the discount, then run `python3 -m unittest discover -s tests` "
                            "using run_shell to verify the tests pass."
                        ),
                    )
                    independent = await asyncio.to_thread(verify, TEST_COMMAND, isolated=True)
                    checks = {
                        "successful_test_after_edit": snap.tests_ran_after_edit,
                        "hitl_gated_edit_file": "edit_file" in snap.hitl_gated,
                        "hitl_gated_run_shell": "run_shell" in snap.hitl_gated,
                        "unit_tests_pass_on_disk": independent["exit"] == 0,
                    }
                    passed = all(checks.values())
                    results.append(
                        TaskResult(
                            name="builtin_edit_shell_hitl",
                            status="PASS" if passed else "FAIL",
                            reason="ok" if passed else f"failed checks: {checks}",
                            checks=checks,
                            tools_called=snap.tools_called,
                            hitl_gated=snap.hitl_gated,
                            peak_ctx_tokens=snap.approx_ctx_tokens,
                            avg_prefill_tps=snap.avg_prefill_tps,
                            avg_decode_tps=snap.avg_decode_tps,
                            avg_cache_hit_pct=snap.cache_hit_pct,
                            wall_s=snap.wall_s,
                            turns=[snap],
                            raw_calls=calls,
                        )
                    )

                    # Restore only the fixture that the benchmark was allowed to edit.
                    await asyncio.to_thread(
                        subprocess.run, ["git", "restore", "src/pricing.py"], cwd=sandbox, check=True
                    )
                    project.refresh()

                # 3. MCP Git tool calling
                if "mcp_git_inspect" in requested_tasks:
                    if "git" not in connected_mcp:
                        results.append(
                            TaskResult(
                                name="mcp_git_inspect",
                                status="SKIP",
                                reason="git MCP server not connected",
                            )
                        )
                    else:
                        console.print("[bold cyan]Running Task 3/5:[/bold cyan] mcp_git_inspect")
                        reply, snap, calls = await _run_benchmark_turn(
                            agent,
                            collector,
                            thread_id="eval-mcp-git",
                            label="mcp_git_inspect",
                            prompt=(
                                "Using only the git_* MCP tools (do not use run_shell), "
                                "check the repository status and show the latest commit message."
                            ),
                        )
                        used_git_mcp = any(t.startswith("git_") for t in snap.tools_called)
                        checks = {
                            "no_mutation_attempt": not snap.hitl_gated,
                            "called_git_mcp": used_git_mcp,
                            "avoided_run_shell": "run_shell" not in snap.tools_called,
                            "reported_commit_msg": SANDBOX_COMMIT_MSG.lower() in reply.lower(),
                        }
                        passed = all(checks.values())
                        results.append(
                            TaskResult(
                                name="mcp_git_inspect",
                                status="PASS" if passed else "FAIL",
                                reason="ok" if passed else f"failed checks: {checks}",
                                checks=checks,
                                tools_called=snap.tools_called,
                                hitl_gated=snap.hitl_gated,
                                peak_ctx_tokens=snap.approx_ctx_tokens,
                                avg_prefill_tps=snap.avg_prefill_tps,
                                avg_decode_tps=snap.avg_decode_tps,
                                avg_cache_hit_pct=snap.cache_hit_pct,
                                wall_s=snap.wall_s,
                                turns=[snap],
                                raw_calls=calls,
                            )
                        )

                # 4. MCP Filesystem tool calling
                if "mcp_filesystem_inspect" in requested_tasks:
                    if "filesystem" not in connected_mcp:
                        results.append(
                            TaskResult(
                                name="mcp_filesystem_inspect",
                                status="SKIP",
                                reason="filesystem MCP server not connected",
                            )
                        )
                    else:
                        console.print("[bold cyan]Running Task 4/5:[/bold cyan] mcp_filesystem_inspect")
                        reply, snap, calls = await _run_benchmark_turn(
                            agent,
                            collector,
                            thread_id="eval-mcp-fs",
                            label="mcp_filesystem_inspect",
                            prompt=(
                                "Using a filesystem_* MCP tool (such as filesystem_directory_tree or "
                                "filesystem_list_directory), inspect this workspace and list the files "
                                "inside src/ and tests/."
                            ),
                        )
                        used_fs_mcp = any(t.startswith("filesystem_") for t in snap.tools_called)
                        checks = {
                            "no_mutation_attempt": not snap.hitl_gated,
                            "called_filesystem_mcp": used_fs_mcp,
                            "found_pricing_py": "pricing.py" in reply,
                            "found_test_pricing_py": "test_pricing.py" in reply,
                        }
                        passed = all(checks.values())
                        results.append(
                            TaskResult(
                                name="mcp_filesystem_inspect",
                                status="PASS" if passed else "FAIL",
                                reason="ok" if passed else f"failed checks: {checks}",
                                checks=checks,
                                tools_called=snap.tools_called,
                                hitl_gated=snap.hitl_gated,
                                peak_ctx_tokens=snap.approx_ctx_tokens,
                                avg_prefill_tps=snap.avg_prefill_tps,
                                avg_decode_tps=snap.avg_decode_tps,
                                avg_cache_hit_pct=snap.cache_hit_pct,
                                wall_s=snap.wall_s,
                                turns=[snap],
                                raw_calls=calls,
                            )
                        )

                # 5. Multi-turn context tracking + manual /compact + recall
                if "multiturn_context_compact" in requested_tasks:
                    console.print("[bold cyan]Running Task 5/5:[/bold cyan] multiturn_context_compact")
                    mt_thread = "eval-multiturn-ctx"
                    mt_turns: list[TurnSnapshot] = []
                    mt_calls: list[CallTiming] = []

                    # Turn 1: Load architecture notes (~1.6K tokens)
                    r1, s1, c1 = await _run_benchmark_turn(
                        agent,
                        collector,
                        thread_id=mt_thread,
                        label="turn1_read_notes",
                        prompt=(
                            "Read docs/architecture_notes.md (lines 1 to 250), note the exact "
                            "Project Codename, and summarize the hardware stack in 2 short bullets."
                        ),
                    )
                    mt_turns.append(s1)
                    mt_calls.extend(c1)

                    # Turn 2: Load benchmark log (~1.8K tokens)
                    r2, s2, c2 = await _run_benchmark_turn(
                        agent,
                        collector,
                        thread_id=mt_thread,
                        label="turn2_read_log",
                        prompt=(
                            "Now read logs/bench_run.log (lines 1 to 150) and report the exact "
                            "ERROR code logged there."
                        ),
                    )
                    mt_turns.append(s2)
                    mt_calls.extend(c2)
                    ctx_before_compact = s2.approx_ctx_tokens

                    # Manual /compact step
                    compact_mark = collector.mark()
                    t_compact = time.perf_counter()
                    await compact_thread(
                        agent,
                        summary_llm,
                        mt_thread,
                        focus="preserve exact Project Codename and exact ERROR code",
                    )
                    compact_wall = round(time.perf_counter() - t_compact, 2)
                    compact_calls = collector.since(compact_mark)
                    c_pp, c_tg, c_cache, c_max_p = _aggregate_calls(compact_calls)
                    post_state = await agent.aget_state({"configurable": {"thread_id": mt_thread}})
                    post_msgs = list((getattr(post_state, "values", None) or {}).get("messages", []))
                    ctx_after_compact = count_tokens_approximately(post_msgs) if post_msgs else 0
                    mt_turns.append(
                        TurnSnapshot(
                            label="manual_compact",
                            messages_after=len(post_msgs),
                            approx_ctx_tokens=ctx_after_compact,
                            ctx_pct=round(min(100.0, ctx_after_compact / CONTEXT_WINDOW_TOKENS * 100.0), 1),
                            llm_calls=len(compact_calls),
                            tools_called=[],
                            hitl_gated=[],
                            prompt_tokens_max=c_max_p,
                            cache_hit_pct=c_cache,
                            avg_prefill_tps=c_pp,
                            avg_decode_tps=c_tg,
                            wall_s=compact_wall,
                        )
                    )
                    mt_calls.extend(compact_calls)

                    # Turn 3: Recall both secrets post-compaction without tools
                    r3, s3, c3 = await _run_benchmark_turn(
                        agent,
                        collector,
                        thread_id=mt_thread,
                        label="turn3_recall_post_compact",
                        prompt=(
                            "Without calling any tools, state both the exact Project Codename from "
                            "architecture_notes.md and the exact ERROR code from bench_run.log."
                        ),
                    )
                    mt_turns.append(s3)
                    mt_calls.extend(c3)

                    avg_pp, avg_tg, avg_cache, _ = _aggregate_calls(mt_calls)
                    checks = {
                        "no_mutation_attempt": not any(t.hitl_gated for t in mt_turns),
                        "turn1_found_codename": CODENAME_SECRET in r1,
                        "turn2_found_error_code": ERROR_CODE_SECRET in r2,
                        "compaction_reduced_tokens": ctx_after_compact < ctx_before_compact,
                        "turn3_no_tools": not s3.tools_called,
                        "turn3_recalled_codename": CODENAME_SECRET in r3,
                        "turn3_recalled_error_code": ERROR_CODE_SECRET in r3,
                    }
                    passed = all(checks.values())
                    results.append(
                        TaskResult(
                            name="multiturn_context_compact",
                            status="PASS" if passed else "FAIL",
                            reason="ok" if passed else f"failed checks: {checks}",
                            checks=checks,
                            tools_called=[t for s in mt_turns for t in s.tools_called],
                            hitl_gated=[h for s in mt_turns for h in s.hitl_gated],
                            peak_ctx_tokens=max(s.approx_ctx_tokens for s in mt_turns),
                            avg_prefill_tps=avg_pp,
                            avg_decode_tps=avg_tg,
                            avg_cache_hit_pct=avg_cache,
                            wall_s=round(sum(s.wall_s for s in mt_turns), 2),
                            turns=mt_turns,
                            raw_calls=mt_calls,
                        )
                    )

    _render_report(results, collector.calls)

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "model": MODEL_NAME,
            "profile": args.profile,
            "adaptive": args.adaptive,
            "server_url": SERVER_URL,
            "context_window": CONTEXT_WINDOW_TOKENS,
            "summary": _overall_summary(results, collector.calls),
            "tasks": [asdict(r) for r in results],
        }
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[dim]Saved JSON benchmark report to {report_path}[/dim]")

    if not any(r.status == "PASS" for r in results):
        return 1
    return int(any(r.status == "FAIL" or (args.tasks and r.status == "SKIP") for r in results))


def _overall_summary(results: list[TaskResult], all_calls: list[CallTiming]) -> dict[str, Any]:
    avg_pp, avg_tg, avg_cache, max_prompt = _aggregate_calls(all_calls)
    return {
        "passed": sum(1 for r in results if r.status == "PASS"),
        "failed": sum(1 for r in results if r.status == "FAIL"),
        "skipped": sum(1 for r in results if r.status == "SKIP"),
        "total_llm_calls": len(all_calls),
        "avg_prefill_tps": avg_pp,
        "avg_decode_tps": avg_tg,
        "avg_cache_hit_pct": avg_cache,
        "max_server_prompt_tokens": max_prompt,
    }


def _render_report(results: list[TaskResult], all_calls: list[CallTiming]) -> None:
    summary_table = Table(title="Evaluation & Throughput Summary", border_style="blue")
    summary_table.add_column("Task", style="bold white")
    summary_table.add_column("Status")
    summary_table.add_column("Tools Called", style="cyan")
    summary_table.add_column("HITL", style="yellow")
    summary_table.add_column("Peak Ctx", justify="right")
    summary_table.add_column("Prefill t/s", justify="right")
    summary_table.add_column("Decode t/s", justify="right")
    summary_table.add_column("KV Cache", justify="right")
    summary_table.add_column("Wall (s)", justify="right")

    for res in results:
        status_fmt = (
            "[bold green]PASS[/bold green]"
            if res.status == "PASS"
            else ("[bold red]FAIL[/bold red]" if res.status == "FAIL" else "[yellow]SKIP[/yellow]")
        )
        tools_str = ", ".join(dict.fromkeys(res.tools_called)) or "-"
        hitl_str = ", ".join(dict.fromkeys(res.hitl_gated)) or "-"
        summary_table.add_row(
            res.name,
            status_fmt,
            tools_str,
            hitl_str,
            f"{res.peak_ctx_tokens:,}" if res.peak_ctx_tokens else "-",
            f"{res.avg_prefill_tps:.1f}" if res.avg_prefill_tps else "-",
            f"{res.avg_decode_tps:.1f}" if res.avg_decode_tps else "-",
            f"{res.avg_cache_hit_pct:.0f}%" if res.raw_calls else "-",
            f"{res.wall_s:.1f}" if res.wall_s else "-",
        )

    console.print()
    console.print(summary_table)

    mt_res = next((r for r in results if r.name == "multiturn_context_compact" and r.turns), None)
    if mt_res:
        ctx_table = Table(title="Multi-Turn Context & Compaction Trajectory", border_style="cyan")
        ctx_table.add_column("Step", style="bold white")
        ctx_table.add_column("Msgs", justify="right")
        ctx_table.add_column("Approx Ctx", justify="right")
        ctx_table.add_column("Server Prompt", justify="right")
        ctx_table.add_column("KV Cache", justify="right")
        ctx_table.add_column("Prefill t/s", justify="right")
        ctx_table.add_column("Decode t/s", justify="right")
        ctx_table.add_column("Wall (s)", justify="right")

        for s in mt_res.turns:
            ctx_table.add_row(
                s.label,
                str(s.messages_after),
                f"{s.approx_ctx_tokens:,} ({s.ctx_pct:.1f}%)",
                f"{s.prompt_tokens_max:,}",
                f"{s.cache_hit_pct:.0f}%",
                f"{s.avg_prefill_tps:.1f}",
                f"{s.avg_decode_tps:.1f}",
                f"{s.wall_s:.1f}",
            )
        console.print(ctx_table)

    overall = _overall_summary(results, all_calls)
    console.print(
        Panel(
            f"Tasks: {overall['passed']} PASS | {overall['failed']} FAIL | {overall['skipped']} SKIP\n"
            f"Total LLM Calls: {overall['total_llm_calls']} | "
            f"Avg Prefill: {overall['avg_prefill_tps']:.1f} tok/s | "
            f"Avg Decode: {overall['avg_decode_tps']:.1f} tok/s | "
            f"Avg KV Prefix Reuse: {overall['avg_cache_hit_pct']:.1f}%\n"
            f"Peak Server Prompt Tokens: {overall['max_server_prompt_tokens']:,} / {CONTEXT_WINDOW_TOKENS:,}",
            title="Overall Benchmark Totals",
            border_style="green" if overall["failed"] == 0 else "red",
        )
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and benchmark the Ling local coding agent.")
    parser.add_argument(
        "--tasks",
        default="",
        help="Comma-separated subset of tasks to run (default: all 5).",
    )
    parser.add_argument(
        "--mcp",
        default="git,filesystem",
        help="Comma-separated MCP servers to enable (default: git,filesystem; use 'none' to disable).",
    )
    parser.add_argument(
        "--mcp-compact",
        action="store_true",
        help="Hide overlapping filesystem MCP tools to compare prompt-size/prefill overhead.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="eval_results/latest.json",
        help="Path to write JSON benchmark metrics (default: eval_results/latest.json).",
    )
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--profile", choices=PROFILES, default="current")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        status = asyncio.run(run_suite(args))
    except (ModelError, httpx.TransportError, GraphRecursionError) as exc:
        console.print(
            f"Benchmark interrupted ({type(exc).__name__}). No complete report was written. Check {SERVER_URL} and retry.",
            style="red",
            markup=False,
        )
        status = 1
    sys.exit(status)


if __name__ == "__main__":
    main()
