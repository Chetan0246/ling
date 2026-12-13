"""Regressions found in the local agent audit."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent import benchmark, main
from agent.controller import Policy, checks, verify
from agent.tools import _python_search, journal, run_shell, search_files, write_file


@pytest.mark.parametrize("scripts", [None, "test", [], {"test": False, "lint": ""}])
def test_bad_npm_scripts_do_not_crash_or_add_checks(tmp_path, scripts):
    import json

    (tmp_path / "package.json").write_text(json.dumps({"scripts": scripts}))
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test.js").write_text("test()")
    assert checks(tmp_path) == []


def test_python_discovery(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    file = tests / "test_demo.py"
    file.write_text("def test_demo(): assert False")
    assert checks(tmp_path) == ["python3 -m pytest -q"]
    file.write_text("import unittest\nclass Demo(unittest.TestCase): pass")
    (tmp_path / "pyproject.toml").write_text('[project]\nname="demo"')
    assert checks(tmp_path) == ["python3 -m unittest discover -s tests"]


def test_no_tests_never_passes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tests").mkdir()
    result = verify("python3 -m unittest discover -s tests")
    assert result["exit"] < 0
    assert "No tests collected" in result["output"]


def test_search_exclusions_win_over_positive_glob(tmp_path):
    for directory in ("nested/vendor", "node_modules", "nested/.env.local", "src"):
        target = tmp_path / directory
        target.mkdir(parents=True)
        (target / "sample.py").write_text("marker")
    args = {"directory": str(tmp_path), "pattern": "marker", "glob": "*.py"}
    assert search_files.invoke(args) == "src/sample.py:1:marker"
    assert _python_search(tmp_path, "marker", "*.py", False) == "src/sample.py:1:marker"


def test_non_utf8_and_invalid_shell_input():
    assert run_shell.invoke({"command": r"printf '\377'"}).startswith("exit_code=0")
    assert run_shell.invoke({"command": "echo \x00"}).startswith("Error:")


def test_malformed_and_outside_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    req = SimpleNamespace(tool_call={"id": "1", "name": "read_file", "args": {"path": "\x00"}})
    assert Policy(tmp_path).blocked(req)
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "elsewhere"
    outside.write_text("external instructions")
    (root / "AGENTS.md").symlink_to(outside)
    assert main.load_repo_instructions(root) is None


@pytest.mark.parametrize("decision", ["reject", "approve"])
def test_approval_only_valid_for_reviewed_content(tmp_path, monkeypatch, decision):
    monkeypatch.chdir(tmp_path)
    state = {"approved": {}, "undo": [], "changed": set()}
    token = journal.set(state)
    try:
        monkeypatch.setattr(main, "_ainput", AsyncMock(return_value=decision))
        args = {"path": "new.py", "content": "x = 1"}
        actions = [{"action_requests": [{"name": "write_file", "args": args}]}]
        asyncio.run(main._prompt_for_decisions(actions, tmp_path))
        if decision == "reject":
            assert not state["approved"]
        assert "Error" in write_file.invoke({**args, "content": "x = 2"})
        assert not Path("new.py").exists()
    finally:
        journal.reset(token)


def test_invalid_benchmark_request_rejected():
    assert asyncio.run(benchmark.run_suite(benchmark.parse_args(["--tasks", "typo"]))) == 2


def test_benchmark_only_runs_exact_check():
    assert "Error" in benchmark.fixture_tests.invoke({"command": "echo hi"})


def test_cli_survives_server_disconnect(monkeypatch, tmp_path):
    from langchain_core.exceptions import ModelConnectionError

    from agent.project import Project

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "check_server_health", lambda *a: True)
    monkeypatch.setattr(main, "_ainput", AsyncMock(side_effect=["inspect", "/exit"]))
    monkeypatch.setattr(main, "run_turn", AsyncMock(side_effect=ModelConnectionError("offline")))
    asyncio.run(main.async_main(["--mcp", "none", "--db", str(tmp_path / "cli.sqlite")]))
    assert "Interrupted" in Project(tmp_path, tmp_path).command("/history")


def test_real_graph_approval_resume_and_undo(tmp_path, monkeypatch):
    """Simulate just the model transport, including a streamed tool call."""
    import json

    import httpx

    from agent.tools import undo_last

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "_ainput", AsyncMock(return_value="approve"))
    args = {"path": "example.py", "content": "value = 3\n"}
    tool_call = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "write_file", "arguments": json.dumps(args)},
    }
    replies = iter([({"tool_calls": [tool_call]}, "tool_calls"), ({"content": "Done"}, "stop")])

    def respond(request):
        delta, finish = next(replies)
        chunk = {
            "id": "test",
            "model": "fixture",
            "object": "chat.completion.chunk",
            "created": 1,
            "choices": [{"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": finish}],
        }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
        )

    async def run():
        state = {"approved": {}, "undo": [], "changed": set()}
        token = journal.set(state)
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                agent, *_ = main.build_agent_session(http_async_client=client)
                await main.run_turn(
                    agent,
                    "Write a file",
                    {"configurable": {"thread_id": "graph-test"}},
                    workspace_dir=tmp_path,
                )
                target = tmp_path / "example.py"
                assert state["changed"] == {target}
                assert target.read_text() == args["content"]
                undo_last(state)
                assert not target.exists()
        finally:
            journal.reset(token)

    asyncio.run(run())


def test_loop_guard_skips_hitl_after_rejection_and_halts(tmp_path, monkeypatch):
    """Repeated or rejected calls must be blocked before HITL prompts the user again."""
    import json

    import httpx

    monkeypatch.chdir(tmp_path)
    prompt_mock = AsyncMock(side_effect=["reject", ""])
    monkeypatch.setattr(main, "_ainput", prompt_mock)

    def _chunk(idx: int):
        tool_call = {
            "index": 0,
            "id": f"call_{idx}",
            "type": "function",
            "function": {"name": "run_shell", "arguments": json.dumps({"command": "echo hi"})},
        }
        return {
            "id": "test",
            "model": "fixture",
            "object": "chat.completion.chunk",
            "created": 1,
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "tool_calls": [tool_call]}, "finish_reason": "tool_calls"}
            ],
        }

    counter = {"n": 0}

    def respond(request):
        counter["n"] += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="data: " + json.dumps(_chunk(counter["n"])) + "\n\ndata: [DONE]\n\n",
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent, *_ = main.build_agent_session(http_async_client=client)
            cfg = {"configurable": {"thread_id": "loop-hitl-test"}}
            await main.run_turn(agent, "Run echo hi", cfg, workspace_dir=tmp_path)
            state = await agent.aget_state(cfg)
            assert "Stopped repeated identical tool-call loop" in str(state.values["messages"][-1].content)
            assert prompt_mock.await_count == 2

    asyncio.run(run())


def test_noop_edit_auto_rejected_and_not_reset_by_other_file_update(tmp_path, monkeypatch):
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    monkeypatch.chdir(tmp_path)
    prompt_mock = AsyncMock(side_effect=AssertionError("should not prompt user"))
    monkeypatch.setattr(main, "_ainput", prompt_mock)

    actions = [
        {"action_requests": [{"name": "edit_file", "args": {"path": "cli.py", "old_text": "a", "new_text": "a"}}]},
        {"action_requests": [{"name": "write_file", "args": {"content": "x = 1"}}]},
    ]
    decisions = asyncio.run(main._prompt_for_decisions(actions, tmp_path))
    assert decisions[0]["type"] == "reject"
    assert "must differ" in decisions[0]["message"]
    assert decisions[1]["type"] == "reject"
    assert "Missing 'path'" in decisions[1]["message"]

    guard = main.LoopGuardMiddleware()
    cli_call = {"name": "edit_file", "args": {"path": "cli.py", "old_text": "a", "new_text": "a"}, "id": "c1"}
    cli_call2 = {"name": "edit_file", "args": {"path": "cli.py", "old_text": "a", "new_text": "a"}, "id": "c2"}
    store_call = {"name": "edit_file", "args": {"path": "store.py", "old_text": "x", "new_text": "y"}, "id": "s1"}
    messages = [
        HumanMessage(content="fix"),
        AIMessage(content="", tool_calls=[cli_call]),
        ToolMessage(content="Error: old_text and new_text are identical. in cli.py", tool_call_id="c1", name="edit_file"),
        AIMessage(content="", tool_calls=[store_call]),
        ToolMessage(content="Updated store.py (1 replacement, matched via exact).", tool_call_id="s1", name="edit_file"),
        AIMessage(content="", tool_calls=[cli_call2]),
    ]
    assert guard.after_model({"messages": messages}, None) is not None
