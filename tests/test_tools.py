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
            for ignored in (".git", ".venv", "vendor", "__pycache__", ".ling_agent", ".lfm_agent", "pkg.egg-info"):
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

        blocked = run_shell.invoke({"command": "rm -rf /"})
        self.assertIn("Blocked destructive shell command", blocked)

    def test_poka_yoke_fences_fuzzy_edit_binary_and_syntax_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py_file = root / "app.py"

            res = write_file.invoke(
                {
                    "path": f"  '{py_file}'  ",
                    "content": "```python\nclass Calc:\n    def add(self, a, b):\n        return a + b\n```",
                }
            )
            self.assertNotIn("```", py_file.read_text(encoding="utf-8"))
            self.assertNotIn("Warning:", res)

            # Indentation-normalized edit_file preserves target indentation
            edited = edit_file.invoke(
                {
                    "path": str(py_file),
                    "old_text": "def add(self, a, b):\n    return a + b",
                    "new_text": "def add(self, a, b):\n    total = a + b\n    return total",
                }
            )
            self.assertIn("indentation-normalized", edited)
            self.assertIn(
                "    def add(self, a, b):\n        total = a + b\n        return total",
                py_file.read_text(encoding="utf-8"),
            )

            # Broken Python syntax triggers a warning without polluting __pycache__
            bad = write_file.invoke({"path": str(py_file), "content": "def broken(:\n"})
            self.assertIn("Python syntax error", bad)

            # Missed edit_file returns closest line numbers for self-healing recovery
            target_js = root / "app.js"
            write_file.invoke(
                {
                    "path": str(target_js),
                    "content": "function alpha() {\n  return 1;\n}\nfunction beta() {\n  return 2;\n}\n",
                }
            )
            missed = edit_file.invoke(
                {
                    "path": str(target_js),
                    "old_text": "function alpha_typo() {\n  return 1;\n}",
                    "new_text": "return 99;",
                }
            )
            self.assertIn("Closest lines in file:", missed)
            self.assertIn("1: function alpha()", missed)

            # Binary files are blocked on read_file
            bin_file = root / "bin.dat"
            bin_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
            self.assertIn("binary file", read_file.invoke({"path": str(bin_file)}).lower())

    def test_list_files_hides_secret_names_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (".env", ".env.local", "id_rsa", "server.pem", ".npmrc"):
                (root / name).write_text("SECRET=1\n", encoding="utf-8")
            (root / "app.py").write_text("print(1)\n", encoding="utf-8")
            (root / "link").symlink_to("/etc/hostname")

            self.assertEqual(list_files.invoke({"directory": str(root)}), "app.py")

    def test_read_file_returns_only_the_requested_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "app.log"
            target.write_text("\n".join(f"line{i}" for i in range(1, 51)) + "\n", encoding="utf-8")
            self.assertEqual(
                read_file.invoke({"path": str(target), "start_line": 3, "end_line": 4}),
                "3: line3\n4: line4",
            )

    def test_edit_preserves_crlf_line_endings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "win.py"
            original = "def a():\r\n    return 1\r\n\r\ndef b():\r\n    return 2\r\n"
            target.write_bytes(original.encode("utf-8"))

            result = edit_file.invoke(
                {"path": str(target), "old_text": "def b():\n    return 2", "new_text": "def b():\n    return 3"}
            )
            self.assertIn("line-ending-normalized", result)
            updated = target.read_bytes().decode("utf-8")
            self.assertEqual(updated.count("\r\n"), original.count("\r\n"))
            self.assertIn("return 3", updated)

    def test_destructive_shell_commands_are_blocked(self) -> None:
        for command in (
            "rm -rf /",
            "rm -rf /*",
            "rm -rf *",
            "rm -rf ../other-repo",
            "git clean -fdx",
            "find . -name '*.py' -delete",
        ):
            self.assertIn("Blocked destructive", run_shell.invoke({"command": command}), command)
        self.assertNotIn("Blocked destructive", run_shell.invoke({"command": "echo ok"}))

    def test_search_rejects_option_like_glob(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = search_files.invoke(
                {"pattern": "x", "directory": tmp, "glob": "--pre=/tmp/evil.sh"}
            )
            self.assertIn("must not start with '-'", result)

    def test_shell_file_write_commands_are_redirected(self) -> None:
        for command in (
            "mkdir -p pkg && cat > pkg/__init__.py << 'EOF'\n__version__ = '0.1'\nEOF",
            "sed -i 's/a/b/' app.py",
            "echo x | tee out.txt",
            "python3 -c \"open('foo.py', 'w').write('x=1')\"",
            "python3 -c \"from pathlib import Path; Path('foo.py').write_text('x=1')\"",
        ):
            self.assertIn("use write_file or edit_file", run_shell.invoke({"command": command}), command)
        self.assertIn("exit_code=0", run_shell.invoke({"command": "python3 -c \"print('read-only')\""}))
        self.assertIn("Missing 'path'", write_file.invoke({"path": "", "content": "x = 1"}))
        self.assertIn("Missing 'path'", edit_file.invoke({"path": "  ", "old_text": "a", "new_text": "b"}))


if __name__ == "__main__":
    unittest.main()
