"""Local conversation storage, independent of the CLI and model provider."""

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .privacy import Context, strictest


@dataclass(frozen=True)
class Session:
    id: int
    title: str
    context: Context
    messages: list[sqlite3.Row]


@contextmanager
def connect():
    path = Path.home() / ".local/share/corvus/corvus.db"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_activity TEXT NOT NULL,
                system_path TEXT,
                context_paths TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY,
                session_id INTEGER NOT NULL REFERENCES sessions(id),
                created_at TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('complete', 'interrupted'))
            );
            CREATE INDEX IF NOT EXISTS messages_by_session ON messages(session_id, id);
        """)
        # First-generation databases have no provenance. Protect their history locally.
        with db:
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(sessions)")}
            if "privacy" not in columns:
                db.execute("ALTER TABLE sessions ADD COLUMN privacy TEXT NOT NULL DEFAULT 'local'")
                db.execute("ALTER TABLE sessions ADD COLUMN workspace TEXT")
                db.execute("ALTER TABLE sessions ADD COLUMN project TEXT")
                db.execute("ALTER TABLE sessions ADD COLUMN profile TEXT")
        yield db


def append_message(
    db: sqlite3.Connection, session_id: int | None, role: str, content: str,
    provider: str, model: str, *, interrupted: bool = False,
    context: Context | None = None,
) -> int:
    """Create a session with its first prompt or append to an existing one."""
    now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    with db:
        if session_id is None:
            if role != "user" or not content.strip():
                raise ValueError("A session must start with a user prompt")
            title = " ".join(content.split())[:80]
            context = context or Context(None, (), "local")
            cursor = db.execute("""
                INSERT INTO sessions (title, created_at, last_activity, system_path, context_paths,
                                      privacy, workspace, project, profile)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (title, now, now, str(context.system_path.absolute()) if context.system_path else None,
                  json.dumps([str(path.absolute()) for path in context.files]),
                  context.privacy, context.workspace, context.project, context.profile))
            session_id = cursor.lastrowid
        else:
            db.execute("UPDATE sessions SET last_activity = ? WHERE id = ?", (now, session_id))
            if context is not None:
                row = db.execute("SELECT privacy FROM sessions WHERE id = ?", (session_id,)).fetchone()
                db.execute("UPDATE sessions SET privacy = ? WHERE id = ?",
                           (strictest(row["privacy"], context.privacy), session_id))
        db.execute("""
            INSERT INTO messages (session_id, created_at, role, content, provider, model, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (session_id, now, role, content, provider, model,
              "interrupted" if interrupted else "complete"))
    return session_id


def list_sessions(db: sqlite3.Connection) -> list[sqlite3.Row]:
    return db.execute("""
        SELECT s.id, s.last_activity, s.title,
               (SELECT model FROM messages WHERE session_id = s.id
                ORDER BY id DESC LIMIT 1) AS model
        FROM sessions AS s ORDER BY s.last_activity DESC, s.id DESC
    """).fetchall()


def load_session(db: sqlite3.Connection, session_id: int) -> Session:
    if not 0 < session_id < 2**63:
        raise ValueError(f"Invalid session ID: {session_id}")
    row = db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown session ID: {session_id}")
    messages = db.execute(
        "SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,)
    ).fetchall()
    return Session(
        session_id,
        row["title"],
        Context(
            Path(row["system_path"]) if row["system_path"] else None,
            tuple(Path(name) for name in json.loads(row["context_paths"])),
            row["privacy"], row["workspace"], row["project"], row["profile"],
        ),
        messages,
    )
