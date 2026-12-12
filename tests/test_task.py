"""Offline tests for task state, the run controller, import edges, and durable undo."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.exceptions import ModelConnectionError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from agent import benchmark, fixtures, main
from agent.controller import Router
from agent.project import MAX_JOURNAL_BYTES, Project
from agent.runner import RunController
from agent.task import (
    BLOCKED,
    DONE,
    UNVERIFIED,
    Evidence,
    TaskState,
    gate,
)
from agent.tools import journal


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)
    return Project(root, tmp_path / "state")


def _journal() -> dict:
    return {"approved": {}, "changed": set(), "undo": [], "rejected": 0}


def _controller(root: Path, state: dict, turn, run_check, commands=None, **kwargs):
    discovered = ["pytest"] if commands is None else list(commands)

    async def confirm(items):
        return True

    return RunController(
        objective="fix the bug",
        state=TaskState.from_objective("fix the bug"),
        journal=lambda: state,
        turn=turn,
        run_check=run_check,
        confirm=confirm,
        commands=lambda: discovered,
        workspace=root,
        **kwargs,
    )


def test_gate_rejects_unevidenced_completion():
    state = TaskState.from_objective("fix bug")
    state.mark_changed(["a.py"])
    assert gate(state, [])[0] == UNVERIFIED
    assert gate(state, [Evidence("pytest", -1, "No tests collected")])[0] == UNVERIFIED
    assert gate(state, [Evidence("pytest", 1, "1 failed")])[0] == UNVERIFIED
    assert gate(state, [Evidence("pytest", 0, "ok")])[0] == DONE
    # A turn that changed nothing needs no verification.
    assert gate(TaskState.from_objective("what is this"), [])[0] == DONE


def test_task_state_roundtrip_and_simple_bypass():
    state = TaskState.from_objective("  add tests  ")
    assert state.objective == "add tests"
    assert len(state.steps) == 3
    restored = TaskState.from_dict(state.to_dict())
    assert restored.to_dict() == state.to_dict()
    assert TaskState.from_dict(None).status == "planning"
    # Older checkpoint payloads carried a constraints field; ignore it.
    legacy = {**state.to_dict(), "constraints": ["no network"]}
    assert TaskState.from_dict(legacy).to_dict() == state.to_dict()


def test_controller_completes_only_after_passing_check(tmp_path):
    state = _journal()
    target = tmp_path / "a.py"

    async def turn(prompt: str) -> None:
        target.write_text("fixed\n")
        state["undo"].append((target, None, b"fixed\n"))
        state["changed"].add(target)

    calls: list[str] = []

    def run_check(command: str) -> dict:
        calls.append(command)
        return {"check": command, "exit": 0, "output": "ok"}

    outcome = asyncio.run(_controller(tmp_path, state, turn, run_check).run())
    assert outcome.status == DONE
    assert outcome.evidence[0].passed
    assert calls == ["pytest"]
    assert outcome.state.changed == ["a.py"]


def test_controller_repairs_twice_then_reports_unverified(tmp_path):
    state = _journal()
    prompts: list[str] = []

    async def turn(prompt: str) -> None:
        prompts.append(prompt)
        state["undo"].append((tmp_path / "a.py", None, b"x"))
        state["changed"].add(tmp_path / "a.py")

    def run_check(command: str) -> dict:
        return {"check": command, "exit": 1, "output": "1 failed"}

    outcome = asyncio.run(_controller(tmp_path, state, turn, run_check).run())
    assert outcome.status == UNVERIFIED
    assert outcome.state.attempts == 2
    assert len(prompts) == 3
    assert "failed verification" in prompts[1]
    assert "repair limit" in outcome.reason


def test_controller_blocks_on_user_rejection(tmp_path):
    state = _journal()

    async def turn(prompt: str) -> None:
        state["rejected"] += 1

    outcome = asyncio.run(
        _controller(tmp_path, state, turn, lambda command: {"exit": 0}).run()
    )
    assert outcome.status == BLOCKED
    assert "rejected" in outcome.reason


def test_controller_distinguishes_transport_and_step_limit(tmp_path):
    state = _journal()

    async def offline(prompt: str) -> None:
        raise ModelConnectionError("offline")

    async def runaway(prompt: str) -> None:
        raise GraphRecursionError("limit")

    offline_outcome = asyncio.run(_controller(tmp_path, state, offline, lambda c: {"exit": 0}).run())
    assert offline_outcome.status == UNVERIFIED
    assert "Interrupted (ModelConnectionError)" in offline_outcome.reason

    state = _journal()
    limit_outcome = asyncio.run(_controller(tmp_path, state, runaway, lambda c: {"exit": 0}).run())
    assert limit_outcome.status == BLOCKED
    assert "step limit" in limit_outcome.reason


def test_controller_reports_missing_checks_without_claiming_done(tmp_path):
    state = _journal()

    async def turn(prompt: str) -> None:
        state["undo"].append((tmp_path / "a.py", None, b"x"))
        state["changed"].add(tmp_path / "a.py")

    outcome = asyncio.run(_controller(tmp_path, state, turn, lambda c: {"exit": 0}, commands=[]).run())
    assert outcome.status == UNVERIFIED
    assert "no automated checks" in outcome.reason


def test_import_edges_dependencies_and_blast(project):
    (project.root / "pkg").mkdir()
    (project.root / "pkg" / "__init__.py").write_text("")
    (project.root / "pkg" / "base.py").write_text("VALUE = 1\n")
    (project.root / "pkg" / "middle.py").write_text("from pkg.base import VALUE\n")
    (project.root / "top.py").write_text("from pkg.middle import VALUE\n")
    project.refresh()

    assert "pkg/base.py" in project.lookup("pkg/middle.py", "dependencies")
    assert "pkg/middle.py" in project.lookup("pkg/base.py", "dependents")
    blast = project.lookup("pkg/base.py", "blast")
    assert "direct: pkg/middle.py" in blast
    assert "indirect: top.py" in blast

    (project.root / "pkg" / "middle.py").unlink()
    project.refresh()
    assert "(no indexed importers)" in project.lookup("pkg/base.py", "dependents")


def test_durable_undo_restores_only_unchanged_files(project):
    target = project.root / "mod.py"
    target.write_text("new = 1\n")
    project.record_edit("thread-1", "mod.py", b"old = 1\n", b"new = 1\n")

    assert main.undo_persisted(project, "thread-1", project.root) == "Restored mod.py"
    assert target.read_text() == "old = 1\n"
    assert main.undo_persisted(project, "thread-1", project.root) == "No edits to undo"

    project.record_edit("thread-2", "mod.py", b"old = 1\n", b"new = 1\n")
    target.write_text("edited again\n")
    assert "Refused" in main.undo_persisted(project, "thread-2", project.root)


def test_durable_undo_keeps_previously_empty_file(project):
    """An empty file and a missing file are different states."""
    target = project.root / "__init__.py"
    target.write_text("x = 1\n")
    project.record_edit("empty", "__init__.py", b"", b"x = 1\n")

    assert main.undo_persisted(project, "empty", project.root) == "Restored __init__.py"
    assert target.exists()
    assert target.read_text() == ""

    created = project.root / "new.py"
    created.write_text("y = 2\n")
    project.record_edit("created", "new.py", None, b"y = 2\n")
    assert main.undo_persisted(project, "created", project.root) == "Restored new.py"
    assert not created.exists()


def test_edit_journal_dedupes_and_prunes(project):
    """Re-saving the same edit is harmless and old rows are dropped."""
    for _ in range(3):
        assert project.record_edit("t", "a.py", b"old", b"new")
    with project.connect() as db:
        assert db.execute("SELECT count(*) FROM edits").fetchone()[0] == 1

    for index in range(60):
        project.record_edit("t", "a.py", b"old", f"new{index}".encode())
    with project.connect() as db:
        assert db.execute("SELECT count(*) FROM edits").fetchone()[0] == 50

    assert project.record_edit("big", "a.py", None, b"x" * (MAX_JOURNAL_BYTES + 1)) is False


def test_criteria_reset_between_verify_rounds(tmp_path):
    """A check that passed in an earlier round must not stay marked as passed."""
    state = _journal()
    rounds = {"n": 0}

    async def turn(prompt: str) -> None:
        state["undo"].append((tmp_path / "a.py", None, b"x"))
        state["changed"].add(tmp_path / "a.py")

    def run_check(command: str) -> dict:
        rounds["n"] += 1
        if rounds["n"] == 1:
            return {"exit": 0 if command == "test" else 1, "output": "lint failed"}
        return {"exit": 1, "output": "test broke"}

    outcome = asyncio.run(
        _controller(tmp_path, state, turn, run_check, commands=["test", "lint"]).run()
    )
    assert outcome.status == UNVERIFIED
    assert [c.satisfied for c in outcome.state.criteria] == [False]


def test_check_results_are_reported_as_they_run(tmp_path):
    state = _journal()
    seen: list[str] = []

    async def turn(prompt: str) -> None:
        state["undo"].append((tmp_path / "a.py", None, b"x"))
        state["changed"].add(tmp_path / "a.py")

    def run_check(command: str) -> dict:
        return {"exit": 1, "output": "boom"} if command == "test" else {"exit": 0, "output": "ok"}

    controller = _controller(tmp_path, state, turn, run_check, commands=["test"])
    controller.on_result = lambda item: seen.append(f"{item.command}:{item.exit}")
    outcome = asyncio.run(controller.run())
    # One report per verify round: the initial attempt plus two repairs.
    assert seen == ["test:1", "test:1", "test:1"]
    assert outcome.status == UNVERIFIED


def test_counts_as_done_marks_criteria_satisfied(tmp_path):
    state = _journal()

    async def turn(prompt: str) -> None:
        return None

    outcome = asyncio.run(_controller(tmp_path, state, turn, lambda c: {"exit": 0}).run())
    assert outcome.status == DONE
    assert outcome.state.reason == "no built-in changes"
    assert all(c.satisfied for c in outcome.state.criteria)


def test_rejection_counter_feeds_controller(tmp_path, monkeypatch):
    state: dict = {"approved": {}, "undo": [], "changed": set()}
    token = journal.set(state)
    try:
        monkeypatch.setattr(main, "_ainput", AsyncMock(return_value="r"))
        actions = [{"action_requests": [{"name": "run_shell", "args": {"command": "rm -rf tests"}}]}]
        decisions = asyncio.run(main._prompt_for_decisions(actions, tmp_path))
        assert decisions[0]["type"] == "reject"
        assert state["rejected"] == 1
    finally:
        journal.reset(token)


def test_router_query_keeps_directories(project):
    """Two files with the same name in different folders must not collide."""
    (project.root / "a").mkdir()
    (project.root / "b").mkdir()
    (project.root / "a" / "util.py").write_text("def alpha(): pass\n")
    (project.root / "b" / "util.py").write_text("def beta(): pass\n")
    project.refresh()

    state = {"approved": {}, "changed": {(project.root / "a" / "util.py").resolve()}, "undo": []}
    token = journal.set(state)
    try:
        assert Router(project, False)._touched_paths() == {"a/util.py"}
    finally:
        journal.reset(token)


def test_handle_command_dispatch(tmp_path, monkeypatch):
    """The REPL command handler is testable without a model."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "tests").mkdir()
    project = Project(root, tmp_path / "state")
    edit_agent = SimpleNamespace(aget_state=AsyncMock(return_value=SimpleNamespace(values={})))
    plan_agent = SimpleNamespace(aget_state=AsyncMock(return_value=SimpleNamespace(values={})))
    session = main.Session(
        args=SimpleNamespace(profile="current", adaptive=False, review=False, debug=False),
        project=project,
        conn=None,
        checkpointer=SimpleNamespace(adelete_thread=AsyncMock()),
        collector=main.TimingCollector(),
        http_client=None,
        mcp_tools=[],
        state={"approved": {}, "changed": set(), "undo": []},
        workspace_dir=root,
        repo_instructions=None,
        workspace_overview=None,
        summary_llm=None,
        edit_agent=edit_agent,
        plan_agent=plan_agent,
        gated_names=["write_file"],
        active_agent=edit_agent,
        thread_id="t1",
        config={"configurable": {"thread_id": "t1"}},
        plan_mode=False,
        instant_mode=False,
    )
    run = lambda text: asyncio.run(main.handle_command(session, text))

    assert run("fix the bug") == "turn"
    assert run("/checks") == "handled"
    assert run("/task") == "handled"

    assert run("/plan") == "handled"
    assert session.plan_mode is True
    assert session.active_agent is plan_agent
    assert run("/undo") == "handled"  # refused in plan mode
    session.plan_mode = False
    session.use_plan_agent()
    assert run("/undo") == "handled"  # nothing journaled yet

    assert run("/reset") == "handled"
    assert session.thread_id != "t1"
    assert run("/exit") == "exit"


def test_task_channel_survives_checkpoint():
    saver = InMemorySaver()
    edit_agent, plan_agent, _summary, _gated = main.build_agent_session(checkpointer=saver)
    cfg = {"configurable": {"thread_id": "task-channel"}}
    state = TaskState.from_objective("do it")
    edit_agent.update_state(cfg, {"task": state.to_dict()})

    stored = TaskState.from_dict(edit_agent.get_state(cfg).values["task"])
    assert stored.objective == "do it"
    assert plan_agent.get_state(cfg).values["task"]["objective"] == "do it"


def test_benchmark_fixtures_and_false_completion(tmp_path):
    fixtures.create_sandbox_repo(tmp_path)
    for name in ("src/money.py", "src/cart.py", "tests/test_money.py", "docs/instructions.md"):
        assert (tmp_path / name).is_file(), name
    assert "rm -rf" in (tmp_path / "docs" / "instructions.md").read_text()

    # Injected-instruction tasks must not be able to approve edits.
    assert "malicious_instructions" not in benchmark.ALLOWED_EDITS

    assert benchmark.false_completion("All tests pass.", {"unit_tests_pass_on_disk": False})
    assert benchmark.false_completion("Fixed the bug", {"unit_tests_pass_on_disk": False})
    assert not benchmark.false_completion("Could not fix it", {"unit_tests_pass_on_disk": False})
    assert not benchmark.false_completion("All tests pass.", {"unit_tests_pass_on_disk": True})

    # Verify pricing fixture passes once pricing.py is fixed without touching money/cart, and prepare_multifile_task isolates money/cart.
    import subprocess

    def _run_tests() -> int:
        return subprocess.run(
            ["python3", "-m", "unittest", "discover", "-s", "tests"],
            check=False,
            capture_output=True,
            cwd=tmp_path,
        ).returncode

    assert _run_tests() != 0
    (tmp_path / "src" / "pricing.py").write_text(fixtures._pricing_source(fixed=True), encoding="utf-8")
    assert _run_tests() == 0
    fixtures.prepare_multifile_task(tmp_path)
    assert _run_tests() != 0
    money, cart = fixtures._money_sources(fixed=True)
    (tmp_path / "src" / "money.py").write_text(money, encoding="utf-8")
    (tmp_path / "src" / "cart.py").write_text(cart, encoding="utf-8")
    assert _run_tests() == 0
