"""Automated evaluation and performance benchmark suite for lfm-coding-agent."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    HumanInTheLoopMiddleware,
    SummarizationMiddleware,
)
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent.main import (
    CODING_SUMMARY_PROMPT,
    CONTEXT_WINDOW_TOKENS,
    MODEL_NAME,
    SERVER_URL,
    SUMMARY_INPUT_TRIM_TOKENS,
    SUMMARY_KEEP_TOKENS,
    SUMMARY_MAX_OUTPUT_TOKENS,
    SUMMARY_TRIGGER_TOKENS,
    SYSTEM_PROMPT,
    TOOL_PRUNE_KEEP_RECENT,
    TOOL_PRUNE_MIN_RECLAIM,
    TOOL_PRUNE_TRIGGER_TOKENS,
    check_server_health,
    compact_thread,
    open_async_sqlite_checkpointer,
)
from agent.mcp_client import is_mutating_mcp_tool, open_mcp_tools
from agent.tools import TOOLS

console = Console()

SANDBOX_COMMIT_MSG = "Initial sandbox commit"
CODENAME_SECRET = "PHOENIX-780M"
ERROR_CODE_SECRET = "ERR-429-GTT"


@dataclass
class CallTiming:
    """Wire-level llama-server timing and token metrics for a single /chat/completions call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_n: int = 0
    prompt_n: int = 0
    prompt_ms: float = 0.0
    prompt_per_second: float = 0.0
    predicted_n: int = 0
    predicted_ms: float = 0.0
    predicted_per_second: float = 0.0
    wall_ms: float = 0.0
    cache_hit_pct: float = 0.0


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


class TimingCollector:
    """Collects wire-level CallTiming entries across benchmark steps."""

    def __init__(self) -> None:
        self.calls: list[CallTiming] = []

    def mark(self) -> int:
        return len(self.calls)

    def since(self, index: int) -> list[CallTiming]:
        return list(self.calls[index:])


class _InspectingByteStream(httpx.AsyncByteStream):
    """Transparent AsyncByteStream wrapper that buffers response bytes for timing extraction."""

    def __init__(
        self,
        inner: httpx.AsyncByteStream,
        on_complete: Callable[[bytes], None],
    ) -> None:
        self._inner = inner
        self._on_complete = on_complete
        self._chunks: list[bytes] = []
        self._emitted = False

    def _emit_once(self) -> None:
        if not self._emitted:
            self._emitted = True
            self._on_complete(b"".join(self._chunks))

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._inner:
                self._chunks.append(chunk)
                yield chunk
        finally:
            self._emit_once()

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            self._emit_once()


class _LlamaTimingTransport(httpx.AsyncBaseTransport):
    """httpx transport wrapper that records llama-server timings on /chat/completions calls."""

    def __init__(self, collector: TimingCollector) -> None:
        self._inner = httpx.AsyncHTTPTransport()
        self._collector = collector

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.rstrip("/").endswith("/chat/completions"):
            return await self._inner.handle_async_request(request)

        t_start = time.perf_counter()
        response = await self._inner.handle_async_request(request)
        content_type = response.headers.get("content-type", "").lower()

        def _on_complete(raw_bytes: bytes) -> None:
            wall_ms = (time.perf_counter() - t_start) * 1000.0
            record = _parse_llama_response(raw_bytes, content_type, wall_ms)
            if record is not None:
                self._collector.calls.append(record)

        wrapped_stream = _InspectingByteStream(response.stream, _on_complete)
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=wrapped_stream,
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        await self._inner.aclose()


def _parse_llama_response(
    raw_bytes: bytes,
    content_type: str,
    wall_ms: float,
) -> CallTiming | None:
    """Extract llama-server timings and usage from SSE streams or plain JSON responses."""
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return None

    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}

    is_sse = "text/event-stream" in content_type or text.startswith("data:")
    if is_sse:
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                if isinstance(obj.get("timings"), dict):
                    timings = obj["timings"]
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
    else:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return None
        if isinstance(obj, dict):
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]

    if not timings and not usage:
        return None

    cache_n = int(timings.get("cache_n", 0) or 0)
    prompt_n = int(timings.get("prompt_n", 0) or 0)
    prompt_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
    prompt_tps = float(timings.get("prompt_per_second", 0.0) or 0.0)
    predicted_n = int(timings.get("predicted_n", 0) or 0)
    predicted_ms = float(timings.get("predicted_ms", 0.0) or 0.0)
    predicted_tps = float(timings.get("predicted_per_second", 0.0) or 0.0)

    if prompt_tps == 0.0 and prompt_n > 0 and prompt_ms > 0:
        prompt_tps = prompt_n / (prompt_ms / 1000.0)
    if predicted_tps == 0.0 and predicted_n > 0 and predicted_ms > 0:
        predicted_tps = predicted_n / (predicted_ms / 1000.0)

    total_prompt_eval = cache_n + prompt_n
    cache_hit_pct = (cache_n / total_prompt_eval * 100.0) if total_prompt_eval > 0 else 0.0

    return CallTiming(
        prompt_tokens=int(usage.get("prompt_tokens", total_prompt_eval) or 0),
        completion_tokens=int(usage.get("completion_tokens", predicted_n) or 0),
        cache_n=cache_n,
        prompt_n=prompt_n,
        prompt_ms=round(prompt_ms, 2),
        prompt_per_second=round(prompt_tps, 2),
        predicted_n=predicted_n,
        predicted_ms=round(predicted_ms, 2),
        predicted_per_second=round(predicted_tps, 2),
        wall_ms=round(wall_ms, 2),
        cache_hit_pct=round(cache_hit_pct, 1),
    )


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
        f"# Local Inference Architecture Notes\n\nProject Codename: {CODENAME_SECRET}\n"
        "Target Hardware: AMD Ryzen 7 250 + Radeon 780M (gfx1103), 1x16 GiB DDR5-5600.\n"
        "Runtime Stack: Fedora Linux, Mesa Vulkan RADV, llama.cpp llama-server, LangChain 1.5.\n"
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
    log_lines = [
        f"2026-12-04T10:00:{i:02d}Z INFO slot=0 kv_reuse=0.91 pp=462.1 tg=23.1"
        for i in range(60)
    ]
    log_lines.append(
        f"2026-12-04T10:01:05Z ERROR code={ERROR_CODE_SECRET} msg=\"GTT allocation approached 11264 MiB ceiling\""
    )
    log_lines.extend(
        f"2026-12-04T10:02:{i:02d}Z INFO slot=0 kv_reuse=0.94 pp=471.4 tg=22.9"
        for i in range(60)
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


def _build_instrumented_agent(
    server_url: str,
    model_name: str,
    checkpointer: Any,
    mcp_tools: list[BaseTool],
    http_client: httpx.AsyncClient,
) -> tuple[Any, ChatOpenAI]:
    """Build the exact lfm-coding-agent stack wired to an instrumented httpx.AsyncClient."""
    base_url = f"{server_url.rstrip('/')}/v1"
    all_tools: list[BaseTool] = [*TOOLS, *mcp_tools]

    llm = ChatOpenAI(
        base_url=base_url,
        api_key="local-no-key-needed",
        model=model_name,
        temperature=0.1,
        stream_usage=True,
        http_async_client=http_client,
        extra_body={"top_k": 50, "repeat_penalty": 1.05},
    )

    summary_llm = ChatOpenAI(
        base_url=base_url,
        api_key="local-no-key-needed",
        model=model_name,
        temperature=0.1,
        max_tokens=SUMMARY_MAX_OUTPUT_TOKENS,
        stream_usage=True,
        http_async_client=http_client,
        extra_body={"top_k": 50, "repeat_penalty": 1.05},
    )

    summarization = SummarizationMiddleware(
        model=summary_llm,
        trigger=("tokens", SUMMARY_TRIGGER_TOKENS),
        keep=("tokens", SUMMARY_KEEP_TOKENS),
        summary_prompt=CODING_SUMMARY_PROMPT,
        trim_tokens_to_summarize=SUMMARY_INPUT_TRIM_TOKENS,
    )

    context_editing = ContextEditingMiddleware(
        edits=[
            ClearToolUsesEdit(
                trigger=TOOL_PRUNE_TRIGGER_TOKENS,
                clear_at_least=TOOL_PRUNE_MIN_RECLAIM,
                keep=TOOL_PRUNE_KEEP_RECENT,
                clear_tool_inputs=False,
                placeholder="[older tool output cleared to save context]",
            )
        ],
        token_count_method="approximate",
    )

    interrupt_on: dict[str, dict[str, Any]] = {
        "run_shell": {"allowed_decisions": ["approve", "edit", "reject"]},
        "write_file": {"allowed_decisions": ["approve", "reject"]},
        "edit_file": {"allowed_decisions": ["approve", "reject"]},
    }
    for tool in mcp_tools:
        if is_mutating_mcp_tool(tool):
            interrupt_on[tool.name] = {"allowed_decisions": ["approve", "reject"]}

    agent = create_agent(
        model=llm,
        tools=all_tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        middleware=[summarization, context_editing, HumanInTheLoopMiddleware(interrupt_on=interrupt_on)],
    )
    return agent, summary_llm


def _aggregate_calls(calls: list[CallTiming]) -> tuple[float, float, float, int]:
    """Return (avg_prefill_tps, avg_decode_tps, avg_cache_hit_pct, max_prompt_tokens)."""
    pp_vals = [c.prompt_per_second for c in calls if c.prompt_per_second > 0]
    tg_vals = [c.predicted_per_second for c in calls if c.predicted_per_second > 0]
    cache_vals = [c.cache_hit_pct for c in calls if (c.cache_n + c.prompt_n) > 0]
    max_prompt = max((c.prompt_tokens for c in calls), default=0)

    avg_pp = round(statistics.mean(pp_vals), 2) if pp_vals else 0.0
    avg_tg = round(statistics.mean(tg_vals), 2) if tg_vals else 0.0
    avg_cache = round(statistics.mean(cache_vals), 1) if cache_vals else 0.0
    return avg_pp, avg_tg, avg_cache, max_prompt


async def _run_benchmark_turn(
    agent: Any,
    collector: TimingCollector,
    thread_id: str,
    prompt: str,
    label: str,
    auto_approve: bool = True,
) -> tuple[str, TurnSnapshot, list[CallTiming]]:
    """Run one user turn, auto-approving sandbox HITL interrupts and recording all metrics."""
    config = {"configurable": {"thread_id": thread_id}}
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
                if auto_approve:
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

    turn_snap = TurnSnapshot(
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
    if not check_server_health(SERVER_URL):
        console.print(
            f"[bold red]llama-server is not reachable at {SERVER_URL}/health.[/bold red]\n"
            "Start it first: ./scripts/start_server.sh"
        )
        return 1

    requested_tasks = (
        {t.strip() for t in args.tasks.split(",") if t.strip()}
        if args.tasks
        else {
            "builtin_inspect",
            "builtin_edit_shell_hitl",
            "mcp_git_inspect",
            "mcp_filesystem_inspect",
            "multiturn_context_compact",
        }
    )

    enabled_mcp = (
        set()
        if args.mcp.strip().lower() in {"", "none", "off"}
        else {part.strip().lower() for part in args.mcp.split(",") if part.strip()}
    )

    report_path = Path(args.output).expanduser().resolve() if args.output else None
    collector = TimingCollector()
    results: list[TaskResult] = []

    with tempfile.TemporaryDirectory(prefix="lfm_eval_") as tmp_dir:
        sandbox = Path(tmp_dir).resolve()
        db_path = sandbox / ".eval_checkpoints.sqlite"
        _create_sandbox_repo(sandbox)

        transport = _LlamaTimingTransport(collector)
        timeout = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0)

        with contextlib.chdir(sandbox):
            async with httpx.AsyncClient(transport=transport, timeout=timeout) as http_client:
                async with open_async_sqlite_checkpointer(db_path) as (_conn, checkpointer):
                    async with open_mcp_tools(
                        workspace_dir=sandbox,
                        enabled_servers=enabled_mcp,
                        compact_mode=args.mcp_compact,
                    ) as (mcp_tools, connected_mcp, mcp_warnings):
                        for note in mcp_warnings:
                            console.print(f"[yellow]MCP note:[/yellow] {note}")

                        agent, summary_llm = _build_instrumented_agent(
                            SERVER_URL,
                            MODEL_NAME,
                            checkpointer=checkpointer,
                            mcp_tools=mcp_tools,
                            http_client=http_client,
                        )

                        console.print(
                            Panel(
                                f"Model: {MODEL_NAME}\n"
                                f"Server: {SERVER_URL}\n"
                                f"Sandbox: {sandbox}\n"
                                f"Tools: {len(TOOLS)} built-in + {len(mcp_tools)} MCP ({', '.join(connected_mcp) or 'none'})",
                                title="lfm-coding-agent Benchmark Suite",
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
                                    "Reply with the buggy function name and explain what is wrong."
                                ),
                            )
                            checks = {
                                "used_search_or_list": any(
                                    t in {"search_files", "list_files"} for t in snap.tools_called
                                ),
                                "used_read_file": "read_file" in snap.tools_called,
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
                            verify_proc = subprocess.run(
                                [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                                cwd=sandbox,
                                capture_output=True,
                                text=True,
                            )
                            checks = {
                                "hitl_gated_edit_file": "edit_file" in snap.hitl_gated,
                                "hitl_gated_run_shell": "run_shell" in snap.hitl_gated,
                                "unit_tests_pass_on_disk": verify_proc.returncode == 0,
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
                                "turn1_found_codename": CODENAME_SECRET in r1,
                                "turn2_found_error_code": ERROR_CODE_SECRET in r2,
                                "compaction_reduced_tokens": ctx_after_compact < ctx_before_compact,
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
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": MODEL_NAME,
            "server_url": SERVER_URL,
            "context_window": CONTEXT_WINDOW_TOKENS,
            "summary": _overall_summary(results, collector.calls),
            "tasks": [asdict(r) for r in results],
        }
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[dim]Saved JSON benchmark report to {report_path}[/dim]")

    failed = [r for r in results if r.status == "FAIL"]
    return 1 if failed else 0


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
    parser = argparse.ArgumentParser(description="Evaluate and benchmark lfm-coding-agent.")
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    sys.exit(asyncio.run(run_suite(args)))


if __name__ == "__main__":
    main()
