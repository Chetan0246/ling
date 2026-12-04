"""Token-efficient file, search, and shell tools for the local coding agent."""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path

from langchain_core.tools import tool

IGNORED_DIRS = frozenset({".git", ".venv", "vendor", "__pycache__", ".lfm_agent"})
IGNORED_DIR_SUFFIXES = (".egg-info",)
MAX_LIST_ENTRIES = 200
MAX_READ_CHARS = 12_000
MAX_SEARCH_MATCHES = 80
MAX_SEARCH_PER_FILE = 25
MAX_SEARCH_CHARS = 8_000
MAX_SEARCH_FILE_BYTES = 2_000_000
SEARCH_TIMEOUT_SECONDS = 15
MAX_SHELL_CHARS = 4_000
SHELL_TIMEOUT_SECONDS = 20


def _resolve_path(raw_path: str) -> Path:
    """Expand user home and normalize path."""
    return Path(raw_path).expanduser().resolve()


def _is_ignored_dir(name: str) -> bool:
    """Return True if a directory name should be excluded from repo scans."""
    return name in IGNORED_DIRS or name.endswith(IGNORED_DIR_SUFFIXES)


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
    for ignored in sorted(IGNORED_DIRS):
        cmd.extend(["--glob", f"!{ignored}/**"])
    for suffix in IGNORED_DIR_SUFFIXES:
        cmd.extend(["--glob", f"!**/*{suffix}/**"])
    if glob.strip():
        cmd.extend(["--glob", glob.strip()])
    cmd.extend(["--", pattern, "."])

    try:
        proc = subprocess.run(
            cmd,
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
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

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _is_ignored_dir(d))
        for filename in sorted(filenames):
            file_path = Path(dirpath, filename)
            rel_path = file_path.relative_to(root).as_posix()

            if glob_filter and not (
                fnmatch.fnmatch(filename, glob_filter)
                or fnmatch.fnmatch(rel_path, glob_filter)
            ):
                continue

            try:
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
    """List relative file paths under a directory, skipping build/venv metadata (max 200 entries)."""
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
            rel = Path(dirpath, filename).relative_to(root).as_posix()
            entries.append(rel)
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
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"Error reading {path}: {exc}"
    selected = [
        f"{idx}: {line}"
        for idx, line in enumerate(lines[start - 1 : end], start=start)
    ]
    output = "\n".join(selected) if selected else "(no lines in requested range)"
    if len(output) > MAX_READ_CHARS:
        return output[:MAX_READ_CHARS] + "\n... (truncated)"
    return output


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a UTF-8 text file, creating parent directories if needed."""
    target = _resolve_path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"Error writing {path}: {exc}"
    line_count = len(content.splitlines())
    return f"Wrote {len(content)} chars ({line_count} lines) to {path}"


@tool
def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace an exact, unique occurrence of old_text with new_text in a UTF-8 file. Always use this instead of run_shell to modify existing files."""
    if not old_text:
        return "Error: old_text must not be empty."

    target = _resolve_path(path)
    if not target.exists():
        return f"Error: File not found: {path}"
    if not target.is_file():
        return f"Error: Not a file: {path}"

    try:
        original = target.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        return f"Error reading {path}: {exc}"

    occurrences = original.count(old_text)
    if occurrences == 0:
        return f"Error: old_text not found in {path}"
    if occurrences > 1:
        return f"Error: old_text matched {occurrences} times in {path}; provide more context."

    updated = original.replace(old_text, new_text, 1)
    try:
        target.write_text(updated, encoding="utf-8")
    except OSError as exc:
        return f"Error writing {path}: {exc}"
    return f"Updated {path} (1 replacement)."


@tool
def run_shell(command: str) -> str:
    """Run tests, linters, builds, or CLI commands (20s timeout); never use run_shell to create or edit files — use edit_file or write_file instead."""
    try:
        proc = subprocess.run(
            command,
            shell=True,
            check=False,
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {SHELL_TIMEOUT_SECONDS}s."

    combined = (proc.stdout + proc.stderr).strip() or "(no output)"
    if len(combined) > MAX_SHELL_CHARS:
        combined = combined[:MAX_SHELL_CHARS] + "\n... (truncated)"
    return f"exit_code={proc.returncode}\n{combined}"


TOOLS = [list_files, search_files, read_file, write_file, edit_file, run_shell]
