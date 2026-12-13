"""Offline unit tests for workspace detection, MCP filtering, HITL panels, and plan mode."""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from langchain.agents.middleware import ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from rich.console import Console

from agent.main import (
    CONTEXT_WINDOW_TOKENS,
    LoopGuardMiddleware,
    _build_file_approval_panel,
    _find_outside_workspace_paths,
    build_agent_session,
    detect_workspace,
    get_workspace_overview,
    load_repo_instructions,
    parse_args,
    resolve_checkpoint_db,
)
from agent.mcp_client import build_default_mcp_config, is_mutating_mcp_tool


def _dummy_tool(x: str = "") -> str:
    """Dummy tool for unit tests."""
    return x


class TestAgentCore(unittest.TestCase):
    def test_detect_workspace_git_and_nongit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            nested = root / "a" / "b"
            nested.mkdir(parents=True)

            # Non-Git fallback
            ws_ng, is_git_ng = detect_workspace(nested)
            self.assertEqual(ws_ng, nested)
            self.assertFalse(is_git_ng)

            # Git root detection from nested subdirectory
            subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, capture_output=True)
            ws_git, is_git = detect_workspace(nested)
            self.assertEqual(ws_git, root)
            self.assertTrue(is_git)

    def test_resolve_checkpoint_db_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            old_xdg = os.environ.get("XDG_STATE_HOME")
            old_ling_db = os.environ.get("LING_CHECKPOINT_DB")
            old_lfm_db = os.environ.get("LFM_CHECKPOINT_DB")
            try:
                os.environ["XDG_STATE_HOME"] = str(ws / "xdg")
                os.environ.pop("LING_CHECKPOINT_DB", None)
                os.environ.pop("LFM_CHECKPOINT_DB", None)

                xdg_db = resolve_checkpoint_db(ws, None)
                self.assertIn("ling/repos/", xdg_db.as_posix())
                self.assertEqual(xdg_db.name, "checkpoints.sqlite")

                os.environ["LING_CHECKPOINT_DB"] = str(ws / "env.sqlite")
                self.assertEqual(resolve_checkpoint_db(ws, None), (ws / "env.sqlite").resolve())

                explicit = resolve_checkpoint_db(ws, str(ws / "cli.sqlite"))
                self.assertEqual(explicit, (ws / "cli.sqlite").resolve())
            finally:
                if old_xdg is None:
                    os.environ.pop("XDG_STATE_HOME", None)
                else:
                    os.environ["XDG_STATE_HOME"] = old_xdg
                if old_ling_db is None:
                    os.environ.pop("LING_CHECKPOINT_DB", None)
                else:
                    os.environ["LING_CHECKPOINT_DB"] = old_ling_db
                if old_lfm_db is None:
                    os.environ.pop("LFM_CHECKPOINT_DB", None)
                else:
                    os.environ["LFM_CHECKPOINT_DB"] = old_lfm_db

    def test_load_repo_instructions_truncates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            self.assertIsNone(load_repo_instructions(ws))

            (ws / "AGENTS.md").write_text("  ", encoding="utf-8")
            self.assertIsNone(load_repo_instructions(ws))

            (ws / "AGENTS.md").write_text("Rule 1.\n" + ("a" * 2500), encoding="utf-8")
            loaded = load_repo_instructions(ws, max_chars=2000)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertLessEqual(len(loaded), 2000)
            self.assertIn("AGENTS.md truncated", loaded)

    def test_mcp_mutating_heuristics_and_nongit_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            servers, warnings = build_default_mcp_config(Path(tmp), {"git"})
            self.assertEqual(servers, {})
            self.assertTrue(any("not a Git repository" in w for w in warnings))

        ro_tool = StructuredTool.from_function(
            _dummy_tool,
            name="git_status",
            metadata={"mcp": {"tool": {"annotations": {"readOnlyHint": True}}}},
        )
        self.assertFalse(is_mutating_mcp_tool(ro_tool))

        merge_tool = StructuredTool.from_function(_dummy_tool, name="git_merge")
        self.assertTrue(is_mutating_mcp_tool(merge_tool))

    def test_workspace_boundary_warning_and_diff_panel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve()
            outside = _find_outside_workspace_paths(
                {"source": str(ws / "ok.py"), "destination": "/tmp/outside_target.py"},
                ws,
            )
            self.assertEqual(outside, [Path("/tmp/outside_target.py").resolve()])

            panel = _build_file_approval_panel(
                "write_file",
                {"path": "/tmp/outside_target.py", "content": "print(1)\n"},
                workspace_dir=ws,
            )
            self.assertEqual(panel.border_style, "red")
            buf = io.StringIO()
            Console(file=buf, width=140, color_system=None).print(panel)
            self.assertIn("OUTSIDE WORKSPACE", buf.getvalue())

            target = ws / "demo.py"
            target.write_text("x = 1\n", encoding="utf-8")
            noop_panel = _build_file_approval_panel(
                "edit_file",
                {"path": str(target), "old_text": "x = 1", "new_text": "x = 1"},
                workspace_dir=ws,
            )
            noop_buf = io.StringIO()
            Console(file=noop_buf, width=140, color_system=None).print(noop_panel)
            self.assertIn("old_text and new_text are identical", noop_buf.getvalue())
            self.assertNotIn("matched 1 times", noop_buf.getvalue())

    def test_plan_mode_excludes_gated_tools_and_shares_state(self) -> None:
        args = parse_args(["--plan", "--mcp-full", "-w", "/tmp"])
        self.assertTrue(args.plan)
        self.assertTrue(args.mcp_full)
        self.assertEqual(args.workspace, Path("/tmp"))

        saver = InMemorySaver()
        extra: list[BaseTool] = [StructuredTool.from_function(_dummy_tool, name="git_merge")]
        edit_agent, plan_agent, _summary_llm, gated = build_agent_session(
            checkpointer=saver,
            mcp_tools=extra,
            repo_instructions="Keep tests passing.",
        )

        self.assertIn("git_merge", gated)
        plan_tool_names = set(plan_agent.nodes["tools"].bound.tools_by_name.keys())
        self.assertTrue(plan_tool_names.isdisjoint(set(gated)))
        self.assertTrue({"list_files", "search_files", "read_file"}.issubset(plan_tool_names))

        cfg = {"configurable": {"thread_id": "unit-share"}}
        edit_agent.update_state(cfg, {"messages": [HumanMessage(content="persisted")]})
        snap = plan_agent.get_state(cfg)
        msgs = snap.values.get("messages", [])
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].content, "persisted")

    def test_instant_flag_workspace_overview_and_thinking_kwargs(self) -> None:
        args = parse_args(["--instant", "--plan"])
        self.assertTrue(args.instant)
        self.assertTrue(args.plan)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / ".git").mkdir()
            (ws / "src").mkdir()
            (ws / "README.md").write_text("# Demo\n", encoding="utf-8")
            overview = get_workspace_overview(ws)
            self.assertIn("README.md", overview)
            self.assertIn("src/", overview)
            self.assertNotIn(".git", overview)

    def test_128k_default_and_loop_guard_blocks_identical_repeats(self) -> None:
        self.assertGreaterEqual(CONTEXT_WINDOW_TOKENS, 131072)

        guard = LoopGuardMiddleware(max_repeats=2, window=6)
        tc1 = {"name": "read_file", "args": {"path": "a.py"}, "id": "c1"}
        tc2 = {"name": "read_file", "args": {"path": "a.py"}, "id": "c2"}
        tc3 = {"name": "read_file", "args": {"path": "a.py"}, "id": "c3"}
        state = {
            "messages": [
                HumanMessage(content="inspect"),
                AIMessage(content="", tool_calls=[tc1]),
                AIMessage(content="", tool_calls=[tc2]),
                AIMessage(content="", tool_calls=[tc3]),
            ]
        }
        req = ToolCallRequest(tool_call=tc3, tool=None, state=state, runtime=None)  # type: ignore[arg-type]

        called = False

        def handler(_r: ToolCallRequest) -> ToolMessage:
            nonlocal called
            called = True
            return ToolMessage(content="ok", tool_call_id="c3", name="read_file")

        result = guard.wrap_tool_call(req, handler)
        self.assertFalse(called)
        self.assertIsInstance(result, ToolMessage)
        assert isinstance(result, ToolMessage)
        self.assertIn("LoopGuard: Blocked repeated identical call", str(result.content))


if __name__ == "__main__":
    unittest.main()
