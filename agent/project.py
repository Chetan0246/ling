"""Local, incremental symbol index and explicit per-workspace notes."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import time
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Parser

from .tools import _is_ignored_dir

GRAMMARS = {
    ".py": tree_sitter_python.language,
    ".js": tree_sitter_javascript.language,
    ".jsx": tree_sitter_javascript.language,
    ".ts": tree_sitter_typescript.language_typescript,
    ".tsx": tree_sitter_typescript.language_tsx,
}
DEFINITIONS = {
    "class_definition",
    "function_definition",
    "function_declaration",
    "class_declaration",
    "method_definition",
    "interface_declaration",
    "type_alias_declaration",
    "variable_declarator",
}
EXCLUDE = {".aws", ".ssh", ".git", ".gnupg", ".codex", ".agents", ".kube"}


def allowed(path: Path, root: Path) -> bool:
    try:
        parts = path.resolve().relative_to(root.resolve()).parts
    except (OSError, RuntimeError, ValueError):
        return False
    return not any(p in EXCLUDE or p.startswith(".env") or p.endswith((".pem", ".key")) for p in parts)


@lru_cache
def grammar(ext):
    return Language(GRAMMARS[ext]())


def symbols(path, data):
    root = Parser(grammar(path.suffix)).parse(data).root_node
    stack = [root]
    lines = data.decode("utf8", "replace").split("\n")
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.named_children))
        kind = node.type
        if kind in DEFINITIONS:
            name = node.child_by_field_name("name")
            if name:
                start = node.start_point.row
                yield (
                    "def",
                    name.text.decode("utf8", "replace"),
                    start + 1,
                    node.end_point.row + 1,
                    lines[start].strip()[:160],
                )
        elif kind in {"identifier", "property_identifier", "type_identifier"}:
            parent = node.parent
            if parent and parent.type in DEFINITIONS and parent.child_by_field_name("name") == node:
                continue
            line = node.start_point.row
            yield (
                "ref",
                node.text.decode("utf8", "replace"),
                line + 1,
                line + 1,
                lines[line].strip()[:160],
            )


class Project:
    def __init__(self, root: Path, directory: Path):
        self.root = root.resolve()
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = directory / (
            "project-" + hashlib.sha256(str(self.root).encode()).hexdigest()[:16] + ".sqlite"
        )
        with closing(self.connect()) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS files(path PRIMARY KEY,stamp);
            CREATE TABLE IF NOT EXISTS symbols(path,kind,name,line,last,signature);
            CREATE INDEX IF NOT EXISTS by_name ON symbols(name,kind);
            CREATE INDEX IF NOT EXISTS by_path ON symbols(path);
            CREATE VIRTUAL TABLE IF NOT EXISTS notes USING fts5(body,source UNINDEXED,stamp UNINDEXED);
            CREATE TABLE IF NOT EXISTS history(created,thread,objective,result);
            """)
        self.path.chmod(0o600)

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def refresh(self):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            old = dict(db.execute("SELECT * FROM files"))
            for base, dirs, files in os.walk(self.root):
                dirs[:] = [d for d in dirs if not d.startswith(".") and not _is_ignored_dir(d)]
                for name in files:
                    p = Path(base, name)
                    if p.suffix not in GRAMMARS or p.is_symlink() or not allowed(p, self.root):
                        continue
                    rel = str(p.relative_to(self.root))
                    try:
                        stat = p.stat()
                        if not p.is_file() or stat.st_size > 512000:
                            continue
                        stamp = f"{stat.st_mtime_ns}:{stat.st_size}"
                        if old.pop(rel, None) == stamp:
                            continue
                        data = p.read_bytes()
                    except OSError:
                        old[rel] = None
                        continue
                    db.execute("DELETE FROM symbols WHERE path=?", (rel,))
                    db.executemany(
                        "INSERT INTO symbols VALUES(?,?,?,?,?,?)",
                        ((rel, *s) for s in symbols(p, data)),
                    )
                    db.execute("INSERT OR REPLACE INTO files VALUES(?,?)", (rel, stamp))
            for table in ("files", "symbols"):
                db.executemany(f"DELETE FROM {table} WHERE path=?", ((p,) for p in old))

    def lookup(self, query="", mode="map", limit=4000):
        with closing(self.connect()) as db:
            if mode in ("definition", "references", "outline"):
                clause = {
                    "definition": "kind='def' AND name=?",
                    "references": "kind='ref' AND name=?",
                    "outline": "kind='def' AND path=?",
                }[mode]
                rows = db.execute(
                    f"SELECT path,line,last,signature FROM symbols WHERE {clause} ORDER BY path,line LIMIT 80",
                    (query,),
                )
            else:
                words = set(re.findall(r"[a-zA-Z_]\w{2,}", query.lower()))
                defs = list(
                    db.execute(
                        "SELECT path,line,last,signature,name FROM symbols WHERE kind='def' ORDER BY path,line"
                    )
                )
                counts = dict(
                    db.execute("SELECT name,count(DISTINCT path) FROM symbols WHERE kind='ref' GROUP BY name")
                )
                related = set()
                for w in sorted(words)[:30]:
                    related.update(
                        r[0] for r in db.execute("SELECT DISTINCT path FROM symbols WHERE name=?", (w,))
                    )

                def score(row):
                    path, _, _, sig, name = row
                    return (
                        20 * (name.lower() in words)
                        + 8 * (path in related)
                        + 4 * sum(w in path.lower() for w in words)
                        + len(words.intersection(re.findall(r"\w+", sig.lower())))
                        + min(5, counts.get(name, 0))
                    )

                rows = [r[:4] for r in sorted(defs, key=score, reverse=True)[:80]]
            return (
                "\n".join(dict.fromkeys(f"{p}:{a}-{b} {s}" for p, a, b, s in rows))[:limit]
                or "(no indexed matches)"
            )

    def remember(self, body, source=""):
        stamp = ""
        if source:
            p = self.root / source
            if not allowed(p, self.root) or not p.is_file():
                raise ValueError("Invalid note source")
            stamp = hashlib.sha256(p.read_bytes()).hexdigest()
        with closing(self.connect()) as db, db:
            return db.execute("INSERT INTO notes VALUES(?,?,?)", (body[:2000], source, stamp)).lastrowid

    def notes(self, query=""):
        words = re.findall(r"\w+", query)[:32]
        sql = "SELECT rowid,* FROM notes"
        params = ()
        if words:
            sql += " WHERE notes MATCH ? ORDER BY rank"
            params = (" OR ".join(f'"{w}"' for w in words),)
        else:
            sql += " ORDER BY rowid DESC"
        with closing(self.connect()) as db:
            result = []
            for i, body, source, stamp in db.execute(sql + " LIMIT 30", params):
                if source:
                    p = self.root / source
                    if (
                        not allowed(p, self.root)
                        or not p.is_file()
                        or hashlib.sha256(p.read_bytes()).hexdigest() != stamp
                    ):
                        continue
                result.append(f"{i} [{source or 'user'}] {body}")
            return "\n".join(result)

    def command(self, line):
        cmd, _, arg = line.partition(" ")
        if cmd == "/project":
            self.refresh()
            return self.lookup(arg)
        if cmd == "/memory":
            return self.notes(arg) or "No matching notes"
        if cmd == "/remember" and arg.strip():
            body, _, source = arg.partition(" @file ")
            return f"Saved note {self.remember(body, source)}"
        with closing(self.connect()) as db, db:
            if cmd == "/forget" and arg.isdigit():
                return (
                    f"Removed {db.execute('DELETE FROM notes WHERE rowid=?', (int(arg),)).rowcount} note(s)"
                )
            if cmd == "/history":
                return (
                    "\n".join(
                        f"{t} {q[:90]} → {r[:250]}"
                        for t, q, r in db.execute(
                            "SELECT thread,objective,result FROM history ORDER BY rowid DESC LIMIT 15"
                        )
                    )
                    or "No tasks"
                )
        return "Usage: /remember TEXT [@file PATH] or /forget ID"

    def record(self, thread, objective, result):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO history VALUES(?,?,?,?)",
                (time.time(), thread, objective, result),
            )
