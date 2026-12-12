import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent import main
from agent.controller import Policy, Router, budget, checks, verify
from agent.mcp_client import is_mutating_mcp_tool
from agent.project import Project
from agent.tools import edit_file, journal, undo_last, write_file


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)
    return Project(root, tmp_path / "state")


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("mod.py", "def example():\n    pass\n"),
        ("mod.js", "function example() {}"),
        ("mod.ts", "function example(): void {}"),
        ("mod.tsx", "function example() {return <span/>}"),
    ],
)
def test_index(project, name, text):
    path = project.root / name
    path.write_text(text)
    (project.root / "client.py").write_text("example()\n")
    project.refresh()
    assert name in project.lookup("example", "definition")
    assert "client.py" in project.lookup("example", "references")
    assert "example" in project.lookup(name, "outline")
    path.write_text(text.replace("example", "renamed"))
    project.refresh()
    assert "renamed" in project.lookup("renamed")
    assert name not in project.lookup("example", "definition")
    path.unlink()
    project.refresh()
    assert name not in project.lookup("renamed", "definition")


def test_project_memory(project):
    path = project.root / "file"
    path.write_text("original")
    key = project.remember("testing instructions", "file")
    again = Project(project.root, project.path.parent)
    assert "instructions" in again.notes("testing")
    path.write_text("modified")
    assert not again.notes("testing")
    assert "Removed 1" in again.command(f"/forget {key}")
    project.record("thread", "task", "result")
    assert "result" in again.command("/history")


def test_approval_and_undo(project, monkeypatch):
    state = {"approved": {}, "undo": [], "changed": set()}
    token = journal.set(state)
    try:
        path = project.root / "sample.py"
        path.write_text("a = 1\n")
        args = {"path": "sample.py", "old_text": "1", "new_text": "2"}
        actions = [{"action_requests": [{"name": "edit_file", "args": args}]}]
        monkeypatch.setattr(main, "_ainput", AsyncMock(return_value="a"))
        assert asyncio.run(main._prompt_for_decisions(actions, project.root)) == [{"type": "approve"}]
        assert "Updated" in edit_file.invoke(args)
        assert "Restored" in undo_last(state)
        assert path.read_text() == "a = 1\n"
        asyncio.run(main._prompt_for_decisions(actions, project.root))
        path.write_text("a = 10\n")
        assert "changed" in edit_file.invoke(args)
        assert path.read_text() == "a = 10\n"
    finally:
        journal.reset(token)


@pytest.mark.parametrize(("ext", "bad"), [("py", "def x("), ("json", "{")])
def test_invalid_edit_is_non_destructive(project, ext, bad):
    target = project.root / f"a.{ext}"
    target.write_text("1")
    assert "rejected" in write_file.invoke({"path": str(target), "content": bad})
    assert target.read_text() == "1"


def test_boundaries(project):
    outside = project.root.parent / "another"
    outside.write_text("private")
    (project.root / "link").symlink_to(outside)
    policy = Policy(project.root)
    for path in ("../another", "link", ".env", ".aws/credentials", ".git/config"):
        req = SimpleNamespace(tool_call={"name": "read_file", "args": {"path": path}, "id": "1"})
        assert policy.blocked(req)
    assert is_mutating_mcp_tool(
        SimpleNamespace(name="unknown", metadata={"mcp": {"tool": {"annotations": {"readOnlyHint": True}}}})
    )


def test_adaptive(project):
    assert budget("hi") == 0
    assert budget("debug crash") > budget("fix typo")
    msgs = [HumanMessage(content="hello")]
    req = SimpleNamespace(
        messages=msgs,
        tools=[],
        model_settings={},
        model=SimpleNamespace(extra_body={}),
        system_message=SystemMessage(content="stable"),
        override=lambda **kw: kw,
    )
    router = Router(project, True)
    assert router.route(req)["model_settings"]["extra_body"]["reasoning_budget_tokens"] == 0
    msgs.append(ToolMessage(content="Error: test", tool_call_id="t"))
    assert router.route(req)["model_settings"]["extra_body"]["reasoning_budget_tokens"] == 4096
    req_none = SimpleNamespace(
        messages=msgs,
        tools=[],
        model_settings={},
        model=SimpleNamespace(extra_body=None),
        system_message=SystemMessage(content="stable"),
        override=lambda **kw: kw,
    )
    assert router.route(req_none)["model_settings"]["extra_body"]["reasoning_budget_tokens"] == 4096


def test_router_kv_prefix_stable(project):
    (project.root / "a.py").write_text("def f():\n    return 1\n")
    project.refresh()
    project.remember("Use atomic edits for inspect rule", "a.py")
    router = Router(project, True)
    human = HumanMessage(content="inspect project rule", id="h1")
    msgs = [human]

    def _req(cur_msgs):
        return SimpleNamespace(
            messages=cur_msgs,
            tools=[],
            model_settings={},
            model=SimpleNamespace(extra_body={}),
            system_message=SystemMessage(content="stable-system"),
            override=lambda **kw: kw,
        )

    step1 = router.route(_req(msgs))
    assert "system_message" not in step1
    step1_human = step1["messages"][0].content
    assert "Use atomic edits" in step1_human
    assert "[Step role:" not in step1_human

    msgs.append(AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"path": "a.py"}, "id": "c1"}]))
    msgs.append(ToolMessage(content="def f(): return 1", tool_call_id="c1", name="read_file"))
    step2 = router.route(_req(msgs))
    assert "system_message" not in step2
    assert step2["messages"][0].content == step1_human
    assert "[Step role:" in step2["messages"][-1].content


def test_loop_reset():
    call = {"name": "read_file", "args": {"path": "a.py"}, "id": "id"}
    msg = AIMessage(content="", tool_calls=[call])
    req = SimpleNamespace(tool_call=call, state={"messages": [msg, msg, HumanMessage(content="again"), msg]})
    assert main.LoopGuardMiddleware()._check_repeat(req) is None


def test_checks(project):
    (project.root / "tests").mkdir()
    (project.root / "package.json").write_text(json.dumps({"scripts": {"test": "echo ok"}}))
    assert checks(project.root) == ["npm run test"]
    assert verify("python3 -c 'print(123)'")["output"].strip() == "123"
    assert verify("python3 -c 'exit(2)'")["exit"] == 2


def test_slot(monkeypatch):
    response = SimpleNamespace(
        status_code=200, json=lambda: [{"id": 0, "n_ctx": 131072, "n_prompt_tokens": 8192}]
    )
    monkeypatch.setattr(main.httpx, "get", lambda *a, **kw: response)
    assert main.fetch_slot_tokens() == (8192, 131072)


def test_pruning_and_compaction_thresholds(monkeypatch):
    llm = main._make_summary_llm(main.SERVER_URL, main.MODEL_NAME)
    summary, editing = main.context_guards(llm)
    messages = []
    for i in range(10):
        call = {"name": "read_file", "args": {"path": "a"}, "id": str(i)}
        messages.extend(
            [AIMessage(content="", tool_calls=[call]), ToolMessage(content="x" * 16000, tool_call_id=str(i))]
        )
    editing.edits[0].apply(messages, count_tokens=main.count_tokens_approximately)
    assert "cleared" in messages[1].content
    assert all(len(m.content) == 16000 for m in messages[-12:] if isinstance(m, ToolMessage))
    fake = AsyncMock(return_value="Retained objective")
    monkeypatch.setattr(summary, "_acreate_summary", fake)
    assert asyncio.run(summary.abefore_model({"messages": messages}, None)) is None
    history = [HumanMessage(content="x" * 12000) for _ in range(24)]
    result = asyncio.run(summary.abefore_model({"messages": history}, None))
    assert fake.await_count == 1
    assert "Retained objective" in str(result["messages"][1].content)
    assert result["messages"][-1] == history[-1]


def test_cli_repair_and_review(project, monkeypatch):
    import socket

    try:
        left, right = socket.socketpair()
        with left, right:
            left.send(b"x")
    except PermissionError:
        pytest.skip("Async SQLite worker needs a local event-loop socket pair")

    from unittest.mock import Mock

    (project.root / "tests").mkdir()
    (project.root / "tests" / "test_example.py").write_text("def test_example(): pass")
    file = project.root / "example.py"
    file.write_text("value = 1")
    prompts = []

    async def simulate(agent, user_input, *args, **kwargs):
        prompts.append(user_input)
        state = journal.get()
        value = len(prompts) + 1
        state["approved"][file] = (file.read_bytes(),f"value = {value}")
        assert "Updated" in edit_file.invoke(
            {"path": str(file), "old_text": str(value - 1), "new_text": str(value)}
        )

    monkeypatch.setattr(main, "run_turn", simulate)
    monkeypatch.setattr(main, "check_server_health", lambda *a: True)
    monkeypatch.setattr(main, "_ainput", AsyncMock(side_effect=["fix value", "/exit"]))
    mock = Mock(
        side_effect=[
            {"exit": 1, "check": "unit", "output": "unexpected value"},
            {"exit": 0, "check": "unit", "output": "ok"},
        ]
    )
    monkeypatch.setattr(main, "verify", mock)
    asyncio.run(
        main.async_main(
            ["--mcp", "none", "--db", str(project.path.parent / "cli.sqlite"), "--auto", "--adaptive"]
        )
    )
    assert mock.call_count == 2
    assert file.read_text() == "value = 3"
    assert "unexpected value" in prompts[-1]
    assert "Passed" in project.command("/history")
