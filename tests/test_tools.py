"""Offline unit tests for agent.tools."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent.tools import (
    _python_search,
    edit_file,
    list_files,
    read_file,
    run_shell,
    search_files,
    write_file,
)


class TestAgentTools(unittest.TestCase):
    def test_list_files_filters_ignored_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ignored in (".git", ".venv", "vendor", "__pycache__", ".lfm_agent", "pkg.egg-info"):
                (root / ignored).mkdir()
                (root / ignored / "skip.txt").write_text("skip\n", encoding="utf-8")
            (root / "src").mkdir()
            (root / "src" / "app.py").write_text("print('ok')\n", encoding="utf-8")

            listing = list_files.invoke({"directory": str(root)})
            self.assertEqual(listing, "src/app.py")

    def test_write_read_and_edit_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "nested" / "demo.py"

            wrote = write_file.invoke({"path": str(target), "content": "alpha\nbeta\ngamma\n"})
            self.assertIn("3 lines", wrote)

            snippet = read_file.invoke({"path": str(target), "start_line": 2, "end_line": 3})
            self.assertIn("2: beta", snippet)
            self.assertIn("3: gamma", snippet)

            self.assertTrue(
                edit_file.invoke({"path": str(target), "old_text": "", "new_text": "x"}).startswith(
                    "Error:"
                )
            )
            self.assertTrue(
                edit_file.invoke(
                    {"path": str(target), "old_text": "missing", "new_text": "x"}
                ).startswith("Error:")
            )

            edited = edit_file.invoke(
                {"path": str(target), "old_text": "beta", "new_text": "BETA"}
            )
            self.assertIn("1 replacement", edited)
            self.assertIn("BETA", target.read_text(encoding="utf-8"))

            # Directory write and binary edit return clean tool errors
            self.assertTrue(
                write_file.invoke({"path": str(root / "nested"), "content": "x"}).startswith(
                    "Error"
                )
            )
            bin_file = root / "bin.dat"
            bin_file.write_bytes(b"\xff\xfe\x00\x01")
            self.assertTrue(
                edit_file.invoke({"path": str(bin_file), "old_text": "a", "new_text": "b"}).startswith(
                    "Error"
                )
            )

    def test_search_files_and_python_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".lfm_agent").mkdir()
            (root / ".lfm_agent" / "checkpoints.sqlite").write_text("find_me\n", encoding="utf-8")
            (root / "mod.py").write_text("def find_me():\n    return 42\n", encoding="utf-8")

            res = search_files.invoke(
                {"pattern": "find_me", "directory": str(root), "glob": "*.py"}
            )
            self.assertIn("mod.py:1:def find_me():", res)
            self.assertNotIn("checkpoints.sqlite", res)

            py_res = _python_search(root, "find_me", "*.py", case_sensitive=False)
            self.assertIn("mod.py:1:def find_me():", py_res)
            self.assertNotIn("checkpoints.sqlite", py_res)

            bad_regex = _python_search(root, "[unclosed", "", case_sensitive=False)
            self.assertTrue(bad_regex.startswith("Error: Invalid regex"))

    def test_run_shell_exit_and_output_cap(self) -> None:
        ok = run_shell.invoke({"command": "echo hello_world"})
        self.assertEqual(ok, "exit_code=0\nhello_world")

        capped = run_shell.invoke({"command": "python3 -c 'print(\"x\" * 5000)'"})
        self.assertIn("truncated", capped)
        self.assertLessEqual(len(capped), 4100)


if __name__ == "__main__":
    unittest.main()
