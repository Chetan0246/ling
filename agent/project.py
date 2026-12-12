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
JS_SUFFIXES = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
MAX_JOURNAL_BYTES = 2_000_000
KEEP_EDITS_PER_THREAD = 50
EDITS_DDL = """
CREATE TABLE IF NOT EXISTS edits(
    id INTEGER PRIMARY KEY,created,thread,path,before_missing,before_hex,after_hash
);
CREATE UNIQUE INDEX IF NOT EXISTS by_edit ON edits(thread,path,after_hash);
"""


def imports(path: Path, text: str) -> list[str]:
    """Return raw import specifiers found in one Python or JavaScript/TypeScript file."""
    if path.suffix == ".py":
        found = re.findall(r"(?m)^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", text)
        return [first or second for first, second in found]
    return re.findall(r"""(?:from|require\()\s*['"](\.[^'"]*)['"]""", text)


def resolve_import(specifier: str, source: str, known: set[str]) -> str | None:
    """Map an import specifier to a repository-relative file when one exists."""
    if not specifier:
        return None
    if specifier.startswith("."):
        depth = len(specifier) - len(specifier.lstrip("."))
        rest = specifier[depth:].replace(".", "/")
        base = Path(source).parent
        for _ in range(max(0, depth - 1)):
            base = base.parent
        stem = base / rest if rest else base
        candidates = [f"{stem}{suffix}" for suffix in JS_SUFFIXES]
        candidates.extend(f"{stem}.py")
        candidates.extend(f"{stem}/__init__.py")
        candidates.extend(f"{stem}/index{suffix}" for suffix in JS_SUFFIXES)
        return next((c for c in candidates if c in known), None)
    module = specifier.replace(".", "/")
    candidates = [f"{module}.py", f"{module}/__init__.py"]
    candidates.extend(f"{module}{suffix}" for suffix in JS_SUFFIXES)
    return next((c for c in candidates if c in known), None)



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
            CREATE TABLE IF NOT EXISTS edges(path,target);
            CREATE INDEX IF NOT EXISTS by_target ON edges(target);
            CREATE INDEX IF NOT EXISTS by_source ON edges(path);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,created,thread,kind,detail);
            """)
            # The edit journal changed shape before release; drop any older table.
            columns = {row[1] for row in db.execute("PRAGMA table_info(edits)")}
            if columns and "after_hash" not in columns:
                db.executescript("DROP TABLE IF EXISTS edits")
            db.executescript(EDITS_DDL)
        self.path.chmod(0o600)

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def refresh(self):
        raw_imports: dict[str, list[str]] = {}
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
                    raw_imports[rel] = imports(p, data.decode("utf8", "replace"))
            for table in ("files", "symbols"):
                db.executemany(f"DELETE FROM {table} WHERE path=?", ((p,) for p in old))
            db.executemany("DELETE FROM edges WHERE path=? OR target=?", ((p, p) for p in old))
            known = {row[0] for row in db.execute("SELECT path FROM files")}
            for rel, specifiers in raw_imports.items():
                db.execute("DELETE FROM edges WHERE path=?", (rel,))
                targets = {
                    target
                    for target in (resolve_import(spec, rel, known) for spec in specifiers)
                    if target and target != rel
                }
                db.executemany("INSERT OR IGNORE INTO edges VALUES(?,?)", ((rel, t) for t in sorted(targets)))

    def lookup(self, query="", mode="map", limit=4000):
        with closing(self.connect()) as db:
            if mode in ("dependencies", "dependents", "blast"):
                return self._edges(db, query, mode, limit)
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
                # Bound the scan: a large repo can hold far more definitions than one turn needs.
                defs = list(
                    db.execute(
                        "SELECT path,line,last,signature,name FROM symbols WHERE kind='def'"
                        " ORDER BY path,line LIMIT 20000"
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

    @staticmethod
    def _edges(db, path: str, mode: str, limit: int) -> str:
        """Return direct imports, direct importers, or the 2-hop dependent blast radius."""
        if mode == "dependencies":
            rows = db.execute("SELECT target FROM edges WHERE path=? ORDER BY target", (path,))
            return "\n".join(f"{path} -> {row[0]}" for row in rows)[:limit] or "(no indexed imports)"
        if mode == "dependents":
            rows = db.execute("SELECT path FROM edges WHERE target=? ORDER BY path", (path,))
            return "\n".join(f"{row[0]} -> {path}" for row in rows)[:limit] or "(no indexed importers)"
        direct = [row[0] for row in db.execute("SELECT path FROM edges WHERE target=? ORDER BY path", (path,))]
        seen, frontier = set(direct), set(direct)
        if frontier:
            marks = ",".join("?" * len(frontier))
            nxt = {
                row[0]
                for row in db.execute(f"SELECT path FROM edges WHERE target IN ({marks})", tuple(frontier))
            }
            seen |= nxt - {path}
        lines = [f"direct: {item}" for item in direct]
        lines += [f"indirect: {item}" for item in sorted(seen - set(direct))]
        return "\n".join(lines)[:limit] or "(no indexed importers)"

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

    def record_edit(self, thread, path, before, after):
        """Persist one built-in edit so /undo survives a restart. False if too large."""
        if len(after) > MAX_JOURNAL_BYTES or (before is not None and len(before) > MAX_JOURNAL_BYTES):
            return False
        after_hash = hashlib.sha256(after).hexdigest()
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO edits"
                "(created,thread,path,before_missing,before_hex,after_hash) VALUES(?,?,?,?,?,?)",
                (
                    time.time(),
                    thread,
                    path,
                    1 if before is None else 0,
                    (before or b"").hex(),
                    after_hash,
                ),
            )
            db.execute(
                "DELETE FROM edits WHERE thread=? AND id NOT IN "
                "(SELECT id FROM edits WHERE thread=? ORDER BY id DESC LIMIT ?)",
                (thread, thread, KEEP_EDITS_PER_THREAD),
            )
        return True

    def recent_edit(self, thread):
        """Return (id, path, before bytes or None, after sha256) for the newest edit."""
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT id,path,before_missing,before_hex,after_hash FROM edits"
                " WHERE thread=? ORDER BY id DESC LIMIT 1",
                (thread,),
            ).fetchone()
        if not row:
            return None
        ident, path, before_missing, before_hex, after_hash = row
        before = None if before_missing else bytes.fromhex(before_hex)
        return ident, path, before, after_hash

    def drop_edit(self, ident):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM edits WHERE id=?", (ident,))

    def event(self, thread, kind, detail=""):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO events(created,thread,kind,detail) VALUES(?,?,?,?)",
                (time.time(), thread, kind, str(detail)[:500]),
            )
