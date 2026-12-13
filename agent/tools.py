"""Token-efficient file, search, and shell tools for the local coding agent."""

from __future__ import annotations

import difflib
import fnmatch
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import threading
import time
from contextvars import ContextVar
from pathlib import Path

from langchain_core.tools import tool

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".browsers",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
        "target",
        ".aws",
        ".ssh",
        ".gnupg",
        ".kube",
        ".codex",
        ".agents",
        ".venv",
        "vendor",
        "__pycache__",
        ".ling_agent",
        ".lfm_agent",
    }
)
IGNORED_DIR_SUFFIXES = (".egg-info",)
MAX_LIST_ENTRIES = 200
MAX_READ_CHARS = 12_000
MAX_SEARCH_MATCHES = 80
MAX_SEARCH_PER_FILE = 25
MAX_SEARCH_CHARS = 8_000
MAX_SEARCH_FILE_BYTES = 2_000_000
SEARCH_TIMEOUT_SECONDS = 15
MAX_SHELL_CHARS = 4_000
SHELL_TIMEOUT_SECONDS = int(os.getenv("LING_SHELL_TIMEOUT", "120"))

_CODE_FENCE_EXTENSIONS = frozenset(
    {
        ".py",
        ".sh",
        ".bash",
        ".json",
        ".js",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".jsx",
        ".html",
        ".css",
        ".c",
        ".cpp",
        ".rs",
        ".go",
        ".yaml",
        ".yml",
    }
)
_DANGEROUS_SHELL_PATTERNS = (
    re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+[\/~](?:\s|$)"),
    re.compile(r"\brm\s+-[a-zA-Z]*f[a-zA-Z]*r?\s+[\/~](?:\s|$)"),
    re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(?!(?:-|--)[a-zA-Z])\S*\*"),
    re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+.*\.\./"),
    re.compile(r"\bgit\s+clean\s+-[a-zA-Z]*[dx]"),
    re.compile(r"\bfind\b.*\s-delete\b"),
    re.compile(r"\bmkfs(?:\.[a-zA-Z0-9]+)?\b"),
    re.compile(r"\bdd\s+if="),
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    re.compile(r"\b(?:shutdown|reboot|poweroff)\b|\binit\s+0\b"),
)
_SHELL_FILE_EDIT_PATTERNS = (
    re.compile(r"(?:^|[;&|]\s*)cat\b[^;\n]*(?:>{1,2}|<<)"),
    re.compile(r"(?:^|[;&|]\s*)tee\b(?:\s+-[a-zA-Z]+)*\s+\S+"),
    re.compile(r"(?:^|[;&|]\s*)sed\s+(?:-\w+\s+)*-i\b"),
    re.compile(r"<<\s*['\"]?[A-Za-z_][A-Za-z0-9_]*['\"]?"),
    re.compile(
        r"(?:^|[;&|]\s*)python(?:\d+(?:\.\d+)?)?\s+-c\b[\s\S]*"
        r"(?:\bopen\s*\([^)]*,\s*['\"][wax+]|\.\s*write_(?:text|bytes)\s*\()"
    ),
)


def _clean_path(raw_path: str) -> str:
    """Strip surrounding quotes, backticks, leading @-mentions, and whitespace."""
    s = str(raw_path).strip().strip("\"'`")
    if s.startswith("@"):
        s = s[1:].strip()
    return s.strip("\"'`")


def _resolve_path(raw_path: str) -> Path:
    """Clean, expand user home, and normalize path."""
    return Path(_clean_path(raw_path)).expanduser().resolve()


def _strip_code_fences(text: str) -> str:
    """Strip outer markdown code fences accidentally emitted around file contents."""
    if not text:
        return ""
    stripped = text.strip()
    match = re.match(r"^`{3,}[a-zA-Z0-9_-]*\r?\n([\s\S]*?)\r?\n?`{3,}$", stripped)
    if match:
        return match.group(1)
    match_inline = re.match(r"^`{3,}[a-zA-Z0-9_-]*\s*([\s\S]*?)\s*`{3,}$", stripped)
    if match_inline:
        return match_inline.group(1)
    return text


def _normalize_smart_quotes(text: str) -> str:
    """Normalize curly quotes to standard ASCII quotes for fuzzy edit matching."""
    return (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u00ab", '"')
        .replace("\u00bb", '"')
    )


# A mutable journal is shared by tool workers within one CLI session only.
journal: ContextVar[dict | None] = ContextVar("journal", default=None)
_lock = threading.Lock()


def snapshot(target):
    return target.read_bytes() if target.exists() else None


def commit(target, content, original):
    with _lock:
        state = journal.get()
        if state is not None and state["approved"].pop(target, None) != (original, content):
            raise OSError("Approval missing or file changed since preview. Read again.")
        if snapshot(target) != original:
            raise OSError("File changed during editing. Read again.")
        if original is not None and b"\x00" in original:
            raise OSError("Binary target")
        if target.suffix.lower() in {".py", ".json", ".bash", ".sh", ".js", ".mjs"}:
            with tempfile.TemporaryDirectory() as tmp:
                candidate = Path(tmp) / target.name
                candidate.write_text(content, encoding="utf8")
                problem = _validate_syntax(candidate)
                if problem:
                    raise OSError(problem.replace("Warning:", "Change rejected:"))
        if snapshot(target) != original:
            raise OSError("Concurrent change detected")
        _atomic_write_text(target, content)
        if state is not None:
            state["undo"].append((target, original, content.encode()))
            state["changed"].add(target)


def undo_last(state):
    if not state["undo"]:
        return "No edits to undo"
    target, before, after = state["undo"][-1]
    if target.resolve() != target or snapshot(target) != after:
        return "Refused undo because the file changed"
    if before is None:
        target.unlink()
    else:
        _atomic_write_text(target, before.decode())
    state["undo"].pop()
    return f"Restored {target}"


def _atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text via temp file + rename, preserving mode if existing."""
    orig_mode = target.stat().st_mode if target.exists() else None
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=target.parent,
            delete=False,
            encoding="utf-8",
        ) as tf:
            tf.write(content)
            temp_path = Path(tf.name)
        if orig_mode is not None:
            os.chmod(temp_path, orig_mode)
        temp_path.replace(target)
    except OSError:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise


def _validate_syntax(target: Path) -> str | None:
    """Run lightweight syntax validation for .py, .json, .sh/.bash, and .js/.mjs files."""
    suffix = target.suffix.lower()
    if suffix == ".py":
        try:
            source = target.read_text(encoding="utf-8")
            compile(source, str(target), "exec", dont_inherit=True)
        except SyntaxError as exc:
            return f"\nWarning: Python syntax error in {target.name} (line {exc.lineno}): {exc.msg}"
        except OSError:
            return None
    elif suffix == ".json":
        try:
            json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return f"\nWarning: JSON syntax error in {target.name}: {exc}"
        except OSError:
            return None
    elif suffix in {".sh", ".bash"}:
        bash_bin = shutil.which("bash")
        if bash_bin:
            try:
                proc = subprocess.run(
                    [bash_bin, "-n", str(target)],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if proc.returncode != 0:
                    err = proc.stderr.strip() or "syntax error"
                    return f"\nWarning: Shell syntax error in {target.name}: {err}"
            except (OSError, subprocess.TimeoutExpired):
                return None
    elif suffix in {".js", ".mjs"}:
        node_bin = shutil.which("node")
        if not node_bin:
            private_node = (
                Path(__file__).resolve().parents[1] / "local-tools/node_modules/node-linux-x64/bin/node"
            )
            if private_node.is_file():
                node_bin = str(private_node)
        if node_bin:
            try:
                proc = subprocess.run(
                    [node_bin, "--check", str(target)],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if proc.returncode != 0:
                    err_lines = (proc.stderr or proc.stdout).strip().splitlines()[:4]
                    return f"\nWarning: JS syntax error in {target.name}: {' | '.join(err_lines)}"
            except (OSError, subprocess.TimeoutExpired):
                return None
    return None


def _match_indent(
    content_text: str,
    target_text: str,
    replacement_text: str,
    splice_text: str | None = None,
) -> tuple[str | None, int]:
    """Match target_text line-by-line ignoring leading whitespace and preserve target indentation."""
    c_lines = content_text.splitlines(keepends=True)
    base_lines = splice_text.splitlines(keepends=True) if splice_text is not None else c_lines
    t_lines = target_text.splitlines()
    t_stripped = [line.strip() for line in t_lines if line.strip()]
    if not t_stripped or len(t_lines) > len(c_lines):
        return None, 0

    matches: list[int] = []
    for idx in range(len(c_lines) - len(t_lines) + 1):
        window = [c_lines[idx + j].strip() for j in range(len(t_lines)) if c_lines[idx + j].strip()]
        if window == t_stripped:
            matches.append(idx)

    if len(matches) != 1:
        return None, len(matches)

    idx = matches[0]
    first_line = base_lines[idx]
    orig_indent = first_line[: len(first_line) - len(first_line.lstrip())]
    dedented_repl = textwrap.dedent(replacement_text)
    adjusted_repl = [
        (orig_indent + line if line.strip() else line) for line in dedented_repl.splitlines(keepends=True)
    ]
    if (
        adjusted_repl
        and base_lines[idx + len(t_lines) - 1].endswith("\n")
        and not adjusted_repl[-1].endswith("\n")
    ):
        adjusted_repl[-1] += "\n"
    updated = "".join(base_lines[:idx]) + "".join(adjusted_repl) + "".join(base_lines[idx + len(t_lines) :])
    return updated, 1


def _fuzzy_replace(content: str, old_text: str, new_text: str) -> tuple[str, bool, str]:
    """Apply 4-tier replacement: exact, CRLF/LF normalized, indentation-tolerant, smart-quote."""
    if not old_text:
        return content, False, "old_text must not be empty."

    if (
        new_text.strip().startswith("```") or new_text.strip().startswith("`")
    ) and not old_text.strip().startswith("`"):
        new_text = _strip_code_fences(new_text)

    if old_text == new_text:
        return content, False, "old_text and new_text are identical."

    exact_count = content.count(old_text)
    if exact_count == 1:
        return content.replace(old_text, new_text, 1), True, "exact"
    if exact_count > 1:
        return content, False, f"old_text matched {exact_count} times; provide more context."

    content_norm = content.replace("\r\n", "\n")
    old_norm = old_text.replace("\r\n", "\n")
    new_norm = new_text.replace("\r\n", "\n")
    uses_crlf = "\r\n" in content

    def _restore(text: str) -> str:
        """Put back the original line endings so one edit never rewrites the file."""
        return text.replace("\n", "\r\n") if uses_crlf else text

    norm_count = content_norm.count(old_norm)
    if norm_count == 1:
        return _restore(content_norm.replace(old_norm, new_norm, 1)), True, "line-ending-normalized"
    if norm_count > 1:
        return content, False, f"old_text matched {norm_count} times; provide more context."

    res_indent, count_indent = _match_indent(content_norm, old_norm, new_norm)
    if count_indent == 1 and res_indent is not None:
        return _restore(res_indent), True, "indentation-normalized"
    if count_indent > 1:
        return content, False, f"old_text matched {count_indent} times; provide more context."

    c_quotes = _normalize_smart_quotes(content_norm)
    t_quotes = _normalize_smart_quotes(old_norm)
    if t_quotes != old_norm or c_quotes != content_norm:
        res_quotes, count_quotes = _match_indent(c_quotes, t_quotes, new_norm, splice_text=content_norm)
        if count_quotes == 1 and res_quotes is not None:
            return _restore(res_quotes), True, "smart-quotes-normalized"

    return content, False, "old_text not found"


def _closest_lines_hint(content: str, old_text: str, max_hints: int = 3) -> str:
    """Return closest matching line numbers/snippets to help local models recover from missed edits."""
    query_lines = [line.strip() for line in old_text.splitlines() if line.strip()]
    if not query_lines:
        return ""
    anchor = query_lines[0][:120]
    file_lines = content.splitlines()
    scored: list[tuple[float, int, str]] = []
    for idx, line in enumerate(file_lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        ratio = difflib.SequenceMatcher(None, anchor, stripped[:120]).ratio()
        if ratio >= 0.45:
            scored.append((ratio, idx, line[:140]))
    if not scored:
        return ""
    scored.sort(key=lambda item: (-item[0], item[1]))
    top = sorted(scored[:max_hints], key=lambda item: item[1])
    formatted = "\n".join(f"  {idx}: {snippet}" for _r, idx, snippet in top)
    return f"\nClosest lines in file:\n{formatted}\nRe-read around these lines before retrying edit_file."


def _is_ignored_dir(name: str) -> bool:
    """Return True if a directory name should be excluded from repo scans."""
    return name in IGNORED_DIRS or name.startswith(".env") or name.endswith(IGNORED_DIR_SUFFIXES)


SECRET_NAMES = frozenset(
    {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", ".netrc", ".pgpass", ".npmrc", ".pypirc"}
)
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx")


def _is_secret_name(name: str) -> bool:
    """Best-effort filter so secret file names never reach the model."""
    return (
        name.startswith(".env")
        or name in SECRET_NAMES
        or name in {"credentials", "credentials.json"}
        or name.endswith(SECRET_SUFFIXES)
    )


def _format_search_results(matches: list[str], truncated: bool) -> str:
    """Format and cap search matches to keep prompt growth bounded."""
    if not matches:
        return "(no matches)"

    output = "\n".join(matches)
    if len(output) > MAX_SEARCH_CHARS:
        output = output[:MAX_SEARCH_CHARS]
        truncated = True
    if truncated:
        output += "\n... (truncated; refine pattern, directory, or glob)"
    return output


def _rg_search(
    rg_bin: str,
    root: Path,
    pattern: str,
    glob: str,
    case_sensitive: bool,
) -> str:
    """Run ripgrep with bounded columns/matches and repo ignore globs."""
    cmd = [
        rg_bin,
        "--no-heading",
        "--line-number",
        "--color=never",
        "--max-columns=200",
        "--max-columns-preview",
        f"--max-count={MAX_SEARCH_PER_FILE}",
    ]
    if not case_sensitive:
        cmd.append("-i")
    # Ripgrep gives later globs precedence, so keep exclusions last.
    if glob.strip():
        cmd.extend(["--glob", glob.strip()])
    cmd.extend(["--no-config", f"--max-filesize={MAX_SEARCH_FILE_BYTES}", "--glob", "!**/.env*/**"])
    for ignored in sorted(IGNORED_DIRS):
        cmd.extend(["--glob", f"!**/{ignored}/**"])
    for suffix in IGNORED_DIR_SUFFIXES:
        cmd.extend(["--glob", f"!**/*{suffix}/**"])
    cmd.extend(["--glob", "!*.pem", "--glob", "!*.key", "--glob", "!.env*"])
    cmd.extend(["--", pattern, "."])

    try:
        proc = subprocess.run(
            cmd,
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=SEARCH_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return f"Error: Search timed out after {SEARCH_TIMEOUT_SECONDS}s."

    if proc.returncode == 1:
        return "(no matches)"
    if proc.returncode not in {0, 1}:
        err = (proc.stderr or proc.stdout).strip() or f"exit_code={proc.returncode}"
        return f"Error: ripgrep failed: {err}"

    lines = [line.removeprefix("./") for line in proc.stdout.splitlines() if line]
    truncated = len(lines) > MAX_SEARCH_MATCHES
    return _format_search_results(lines[:MAX_SEARCH_MATCHES], truncated)


def _python_search(
    root: Path,
    pattern: str,
    glob: str,
    case_sensitive: bool,
) -> str:
    """Fallback regex search when ripgrep is not installed."""
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        return f"Error: Invalid regex pattern: {exc}"

    glob_filter = glob.strip()
    matches: list[str] = []
    truncated = False
    deadline = time.monotonic() + SEARCH_TIMEOUT_SECONDS

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _is_ignored_dir(d))
        # A pathological regex can still stall inside one file; the deadline is checked per file.
        if time.monotonic() > deadline:
            matches.append(f"... (search timed out after {SEARCH_TIMEOUT_SECONDS}s)")
            truncated = True
            break
        for filename in sorted(filenames):
            file_path = Path(dirpath, filename)
            rel_path = file_path.relative_to(root).as_posix()

            if glob_filter and not (
                fnmatch.fnmatch(filename, glob_filter) or fnmatch.fnmatch(rel_path, glob_filter)
            ):
                continue

            try:
                if (
                    not file_path.is_file()
                    or file_path.is_symlink()
                    or _is_secret_name(filename)
                ):
                    continue
                if file_path.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    continue
                with file_path.open("rb") as fh:
                    sample = fh.read(4096)
                if b"\x00" in sample:
                    continue
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            file_hits = 0
            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    clipped_line = line[:200] + ("..." if len(line) > 200 else "")
                    matches.append(f"{rel_path}:{line_no}:{clipped_line}")
                    file_hits += 1
                    if len(matches) >= MAX_SEARCH_MATCHES:
                        truncated = True
                        break
                    if file_hits >= MAX_SEARCH_PER_FILE:
                        break
            if truncated:
                break
        if truncated:
            break

    return _format_search_results(matches, truncated)


@tool
def list_files(directory: str = ".") -> str:
    """List relative file paths under a directory, skipping build/venv metadata and secret files (max 200 entries)."""
    root = _resolve_path(directory)
    if not root.exists():
        return f"Error: Directory not found: {directory}"
    if not root.is_dir():
        return f"Error: Not a directory: {directory}"

    entries: list[str] = []
    truncated = False

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _is_ignored_dir(d))
        for filename in sorted(filenames):
            full = Path(dirpath, filename)
            if _is_ignored_dir(filename) or _is_secret_name(filename) or full.is_symlink():
                continue
            entries.append(full.relative_to(root).as_posix())
            if len(entries) >= MAX_LIST_ENTRIES:
                truncated = True
                break
        if truncated:
            break

    if not entries:
        return "(empty directory)"
    if truncated:
        entries.append(f"... (truncated at {MAX_LIST_ENTRIES} entries)")
    return "\n".join(entries)


@tool
def search_files(
    pattern: str,
    directory: str = ".",
    glob: str = "",
    case_sensitive: bool = False,
) -> str:
    """Search files for a regex pattern using ripgrep (or Python fallback). Optional glob e.g. '*.py'."""
    if not pattern:
        return "Error: pattern must not be empty."

    root = _resolve_path(directory)
    if not root.exists():
        return f"Error: Directory not found: {directory}"
    if not root.is_dir():
        return f"Error: Not a directory: {directory}"
    if glob.strip().startswith("-"):
        return "Error: glob must not start with '-'; pass a glob such as '*.py'."

    rg_bin = shutil.which("rg")
    if rg_bin:
        return _rg_search(rg_bin, root, pattern, glob, case_sensitive)
    return _python_search(root, pattern, glob, case_sensitive)


@tool
def read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
    """Read a UTF-8 text file between 1-based start_line and end_line inclusive."""
    target = _resolve_path(path)
    if not target.exists():
        return f"Error: File not found: {path}"
    if not target.is_file():
        return f"Error: Not a file: {path}"

    start = max(1, start_line)
    end = max(start, end_line)
    try:
        with target.open("rb") as fh:
            if b"\x00" in fh.read(1024):
                return f"Error: {path} appears to be a binary file."
        # Read only the requested window so a huge log never fills memory.
        selected: list[str] = []
        with target.open(encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh, start=1):
                if idx < start:
                    continue
                if idx > end:
                    break
                selected.append(f"{idx}: {line.rstrip(chr(10)).rstrip(chr(13))}")
    except OSError as exc:
        return f"Error reading {path}: {exc}"
    output = "\n".join(selected) if selected else "(no lines in requested range)"
    if len(output) > MAX_READ_CHARS:
        return output[:MAX_READ_CHARS] + "\n... (truncated)"
    return output


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a UTF-8 text file, creating parent directories if needed."""
    if not _clean_path(path):
        return (
            "Error: Missing 'path' argument. Put 'path' before 'content' and keep each write_file under ~120 lines "
            "(extend large files with edit_file)."
        )
    target = _resolve_path(path)
    if target.exists() and target.is_dir():
        return f"Error: {path} is a directory, not a file."
    cleaned = _strip_code_fences(content) if target.suffix.lower() in _CODE_FENCE_EXTENSIONS else content
    try:
        original = snapshot(target)
        if original is not None:
            original.decode("utf8")
        commit(target, cleaned, original)
    except (OSError, UnicodeError) as exc:
        return f"Error writing {path}: {exc}"
    line_count = len(cleaned.splitlines())
    msg = f"Wrote {len(cleaned)} chars ({line_count} lines) to {path}"
    return msg


@tool
def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace an exact (or whitespace/indent-normalized) unique occurrence of old_text with new_text in a UTF-8 file."""
    if not _clean_path(path):
        return "Error: Missing 'path' argument."
    if not old_text:
        return "Error: old_text must not be empty."

    target = _resolve_path(path)
    if not target.exists():
        return f"Error: File not found: {path}"
    if not target.is_file():
        return f"Error: Not a file: {path}"

    try:
        with target.open("rb") as fh:
            if b"\x00" in fh.read(1024):
                return f"Error: {path} appears to be a binary file."
        raw = target.read_bytes()
        original = raw.decode("utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        return f"Error reading {path}: {exc}"

    updated, matched, method = _fuzzy_replace(original, old_text, new_text)
    if not matched:
        hint = _closest_lines_hint(original, old_text) if method == "old_text not found" else ""
        return f"Error: {method} in {path}{hint}"

    try:
        commit(target, updated, raw)
    except (OSError, UnicodeError) as exc:
        return f"Error writing {path}: {exc}"
    msg = f"Updated {path} (1 replacement, matched via {method})."
    return msg


@tool
def run_shell(command: str) -> str:
    """Run tests, linters, builds, or CLI commands (configurable timeout); never use run_shell to create or edit files — use edit_file or write_file instead."""
    if os.getenv("LING_ALLOW_UNSAFE_SHELL") != "1" and os.getenv("LFM_ALLOW_UNSAFE_SHELL") != "1":
        for pattern in _DANGEROUS_SHELL_PATTERNS:
            if pattern.search(command):
                return "Error: Blocked destructive shell command (set LING_ALLOW_UNSAFE_SHELL=1 to override)."
    for pattern in _SHELL_FILE_EDIT_PATTERNS:
        if pattern.search(command):
            return (
                "Error: Do not use run_shell to create or edit files — "
                "use write_file or edit_file instead (write_file creates parent directories automatically)."
            )
    try:
        proc = subprocess.run(
            command,
            shell=True,
            stdin=subprocess.DEVNULL,
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=SHELL_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {SHELL_TIMEOUT_SECONDS}s."

    except (OSError, ValueError) as exc:
        return f"Error: {exc}"

    combined = (proc.stdout + proc.stderr).strip() or "(no output)"
    if len(combined) > MAX_SHELL_CHARS:
        combined = combined[:1000] + "\n... (truncated)\n" + combined[-3000:]
    return f"exit_code={proc.returncode}\n{combined}"


TOOLS = [list_files, search_files, read_file, write_file, edit_file, run_shell]
