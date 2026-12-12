"""Small, read-only code tools backed by local binaries and ast-grep."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ast_grep_py import SgRoot
from langchain_core.tools import tool

from .tools import _resolve_path, _validate_syntax

NODE = Path(__file__).resolve().parents[1] / "local-tools" / "node_modules"
LANGUAGES = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".mjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".sh": "bash",
    ".html": "html",
    ".css": "css",
}


def binary(name: str) -> str | None:
    for base in (Path(sys.executable).parent, NODE / ".bin"):
        executable = shutil.which(str(base / name))
        if executable:
            return executable
    return shutil.which(name)


def browser_shell() -> Path | None:
    return next(
        (NODE.parent / ".browsers").glob(
            "chromium_headless_shell-*/chrome-headless-shell-linux*/chrome-headless-shell"
        ),
        None,
    )


@tool
def structural_search(path: str, pattern: str) -> str:
    """Find code by AST pattern in one file. Use $X for a node or $$$ARGS for many, e.g. print($$$ARGS)."""
    target = _resolve_path(path)
    language = LANGUAGES.get(target.suffix.lower())
    if not language or not pattern.strip():
        return "Error: provide a supported source file and pattern."
    try:
        if not target.is_file() or target.stat().st_size > 1_000_000:
            return "Error: expected a regular source file up to 1 MB."
        root = SgRoot(target.read_text("utf8"), language).root()
        matches = root.find_all(pattern=pattern)
        return (
            "\n".join(f"{m.range().start.line + 1}: {m.text()[:240]}" for m in matches[:30])[:4000]
            or "No structural matches."
        )
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        return f"Error: {exc}"


@tool
def diagnostics(path: str) -> str:
    """Lint a file using Ruff (Python), Biome (JS/TS/JSON), or ShellCheck (shell). Returns concise findings."""
    target = _resolve_path(path)
    ext = target.suffix.lower()
    if ext == ".py":
        name, args = "ruff", ["check", "--isolated", "--no-cache", "--output-format=concise"]
    elif ext in {".sh", ".bash"}:
        name, args = "shellcheck", ["--norc", "--format=gcc"]
        if ext == ".bash":
            args.append("--shell=bash")
    elif ext in {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".json", ".jsonc"}:
        name, args = "biome", ["lint", "--colors=off", "--max-diagnostics=8"]
    else:
        return "Error: unsupported file type."
    try:
        if not target.is_file() or target.stat().st_size > 2_000_000:
            return "Error: expected a regular file up to 2 MB."
        exe = binary(name)
        if not exe:
            warning = _validate_syntax(target)
            return warning or f"{name} unavailable. Run scripts/install_local_tools.sh."
        # Avoid loading project plugins or writing caches into the user's tree.
        with tempfile.TemporaryDirectory() as tmp:
            filename = "source" + ext
            Path(tmp, filename).write_bytes(target.read_bytes())
            proc = subprocess.run(
                [exe, *args, filename],
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=15,
                check=False,
            )
            output = (proc.stdout + proc.stderr).strip().replace(filename, str(target))
            return f"{name} exit_code={proc.returncode}\n{output[:4000]}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Error: {exc}"
