"""Local conversation records, independent of the CLI and model provider."""

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path


@contextmanager
def open_store():
    path = Path.home() / ".local/share/corvus/corvus.db"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                system_path TEXT,
                context_paths TEXT NOT NULL,
                model TEXT NOT NULL,
                updated TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY,
                session_id INTEGER NOT NULL REFERENCES sessions(id),
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('complete', 'interrupted')),
                created TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS history ON messages(session_id, id);
        """)
        yield SessionStore(db)


class SessionStore:
    def __init__(self, db: sqlite3.Connection):
        self.db = db

    def recent(self):
        return self.db.execute("SELECT * FROM sessions ORDER BY updated DESC, id DESC")

    def get(self, session_id: int) -> sqlite3.Row:
        row = self.db.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown session {session_id}")
        return row

    def messages(self, session_id: int):
        return self.db.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,)
        )

    def append(
        self, session_id: int | None, role: str, content: str, provider: str,
        model: str, status: str = "complete", *, system: Path | None = None,
        files: tuple[Path, ...] = (),
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.db:
            if session_id is None:
                title = " ".join(content.split())[:64]
                paths = json.dumps([str(path.absolute()) for path in files])
                session_id = self.db.execute(
                    """INSERT INTO sessions(title, system_path, context_paths, model, updated)
                       VALUES (?, ?, ?, ?, ?)""",
                    (title, str(system.absolute()) if system else None, paths, model, now),
                ).lastrowid
            else:
                self.db.execute(
                    "UPDATE sessions SET model = ?, updated = ? WHERE id = ?",
                    (model, now, session_id),
                )
            self.db.execute(
                """INSERT INTO messages(session_id, role, content, provider, model, status, created)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (session_id, role, content, provider, model, status, now),
            )
        return session_id

    def markdown(self, session_id: int) -> str:
        session = self.get(session_id)
        blocks = [f"# Session {session_id} — {session['title']}"]
        for row in self.messages(session_id):
            heading = f"## {row['role'].title()}"
            if row["role"] == "assistant":
                heading += f" ({row['provider']} / {row['model']}, {row['status']})"
            blocks.extend([heading, row["content"]])
        return "\n\n".join(blocks)
