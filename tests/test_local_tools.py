"""Local diagnostics, structural search and offline MCP routing."""

from types import SimpleNamespace

import pytest

from agent.controller import relevant
from agent.local_tools import binary, diagnostics, structural_search
from agent.mcp_client import (
    _should_keep_tool,
    build_default_mcp_config,
    is_mutating_mcp_tool,
)


def test_syntax_search(tmp_path):
    src = tmp_path / "source.py"
    src.write_text("# print(x)\nprint(  42 )\nprint(y, z)\n")
    result = structural_search.invoke({"path": str(src), "pattern": "print($$$ARGS)"})
    assert "2: print" in result and "3: print" in result and "1:" not in result

    upper = tmp_path / "UPPER.PY"
    upper.write_text("print(1)\n")
    assert "1: print(1)" in structural_search.invoke({"path": str(upper), "pattern": "print($X)"})


@pytest.mark.parametrize(
    ("extension", "content", "expected"),
    [
        ("py", "import os\n", "F401"),
        ("sh", "#!/bin/sh\necho $foo\n", "SC2086"),
        ("ts", "const x = ;", "error"),
    ],
)
def test_local_diagnostics(tmp_path, extension, content, expected):
    if extension == "ts" and not binary("biome"):
        pytest.skip("Optional Biome binary missing")
    src = tmp_path / ("source." + extension)
    src.write_text(content)
    result = diagnostics.invoke({"path": str(src)})
    assert expected in result, result
    assert src.read_text() == content


def test_routing():
    words = {"git", "status", "mcp"}
    assert relevant("git_status", words, False, False)
    assert not relevant("git_commit", words, False, False)
    assert not relevant("filesystem_directory_tree", words, False, False)
    assert not relevant("playwright_browser_snapshot", words, False, False)
    assert relevant("playwright_browser_snapshot", {"browser"}, False, False)
    assert relevant("playwright_browser_click", {"again"}, False, True)
    assert relevant("structural_search", {"refactor"}, False, False)
    assert relevant("git_log", {"continue"}, False, False, recent_tools={"git_status"})
    assert not relevant("filesystem_directory_tree", {"continue"}, False, False, recent_tools={"git_status"})
    assert relevant("structural_search", {"fix"}, False, False, has_errors=True)


def test_local_servers_only(tmp_path):
    configs, warnings = build_default_mcp_config(tmp_path, {"filesystem", "playwright"})
    for name, conf in configs.items():
        assert conf["command"].endswith("/bin/node")
        assert not any("npx" in arg for arg in conf["args"])
        if name == "playwright":
            assert {"--isolated", "--sandbox", "--headless"}.issubset(conf["args"])
    assert len(configs) + len(warnings) == 2


def test_policy_normalizes_mcp_relative_paths(tmp_path, monkeypatch):
    from langchain.agents.middleware.types import ToolCallRequest

    from agent.controller import Policy

    monkeypatch.chdir(tmp_path)
    seen = {}

    def _handler(req):
        seen["args"] = req.tool_call["args"]
        return "ok"

    req = ToolCallRequest(
        tool_call={"id": "c1", "name": "git_status", "args": {"repo_path": "."}},
        tool=None,
        state={},
        runtime=None,
    )
    assert Policy(tmp_path).wrap_tool_call(req, _handler) == "ok"
    assert seen["args"]["repo_path"] == str(tmp_path.resolve())
    tool = SimpleNamespace(name="playwright_browser_navigate", metadata={})
    assert is_mutating_mcp_tool(tool) and _should_keep_tool(tool, True)
    tool.name = "playwright_browser_evaluate"
    assert not _should_keep_tool(tool, True)
