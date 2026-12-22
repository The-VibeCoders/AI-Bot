import json
import os
import sqlite3
import threading
import time
import uuid

from app.core.config import DB_PATH, PROJECTS_DIR, SESSIONS_DIR
from app.core.logging_config import get_logger

logger = get_logger("storage")


class SQLiteStore:
    """Thread-safe local SQLite store for sessions, messages, attachments, projects, and facts."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or DB_PATH
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def _init_schema(self):
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT 'New Chat',
                summary TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS attachments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                display_name TEXT NOT NULL,
                file_type TEXT,
                meta_json TEXT,
                created_at REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS projects (
                id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                path TEXT NOT NULL,
                timestamp REAL NOT NULL,
                PRIMARY KEY (user_id, id)
            );

            CREATE TABLE IF NOT EXISTS facts (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                scope TEXT NOT NULL DEFAULT 'global',
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id ASC);
            CREATE INDEX IF NOT EXISTS idx_attachments_session ON attachments(session_id, id ASC);
            CREATE INDEX IF NOT EXISTS idx_facts_user ON facts(user_id, created_at DESC);
            """
        )
        self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()

    # ── Sessions & Messages ──────────────────────────────────────────

    def save_session(
        self,
        user_id: str,
        session_id: str,
        title: str,
        messages: list[dict],
        attachments: list[dict],
        summary: str = "",
        timestamp: float | None = None,
    ):
        now = timestamp if timestamp is not None else time.time()
        with self._lock:
            cur = self._conn.execute("SELECT created_at FROM sessions WHERE id = ?", (session_id,))
            row = cur.fetchone()
            created_at = row["created_at"] if row else now

            self._conn.execute(
                """
                INSERT INTO sessions (id, user_id, title, summary, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    user_id = excluded.user_id,
                    title = excluded.title,
                    summary = excluded.summary,
                    updated_at = excluded.updated_at
                """,
                (session_id, user_id, title, summary or "", created_at, now),
            )
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.executemany(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                [(session_id, m.get("role", "user"), m.get("content", ""), now) for m in messages],
            )
            self._conn.execute("DELETE FROM attachments WHERE session_id = ?", (session_id,))
            att_rows = []
            for att in attachments:
                meta = {k: v for k, v in att.items() if k not in ("filename", "displayName", "type", "timestamp")}
                att_rows.append((
                    session_id,
                    att.get("filename", ""),
                    att.get("displayName") or att.get("filename", ""),
                    att.get("type"),
                    json.dumps(meta) if meta else None,
                    att.get("timestamp", now),
                ))
            self._conn.executemany(
                """
                INSERT INTO attachments (session_id, filename, display_name, file_type, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                att_rows,
            )
            self._conn.commit()

    def _hydrate_session(self, row: sqlite3.Row) -> dict:
        sid = row["id"]
        msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in self._conn.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC", (sid,)
            ).fetchall()
        ]
        atts = []
        for a in self._conn.execute(
            "SELECT filename, display_name, file_type, meta_json, created_at FROM attachments WHERE session_id = ? ORDER BY id ASC",
            (sid,),
        ).fetchall():
            item = {
                "filename": a["filename"],
                "displayName": a["display_name"],
                "timestamp": a["created_at"],
            }
            if a["file_type"]:
                item["type"] = a["file_type"]
            if a["meta_json"]:
                try:
                    item.update(json.loads(a["meta_json"]))
                except json.JSONDecodeError:
                    pass
            atts.append(item)
        return {
            "id": sid,
            "title": row["title"],
            "summary": row["summary"],
            "messages": msgs,
            "attachments": atts,
            "timestamp": row["updated_at"],
        }

    def load_session(self, user_id: str, session_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE id = ? AND user_id = ?", (session_id, user_id)
            ).fetchone()
            return self._hydrate_session(row) if row else None

    def list_sessions(self, user_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions WHERE user_id = ? ORDER BY updated_at DESC", (user_id,)
            ).fetchall()
            return [self._hydrate_session(r) for r in rows]

    def delete_session(self, user_id: str, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM sessions WHERE id = ? AND user_id = ?", (session_id, user_id)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def rename_session(self, user_id: str, session_id: str, title: str) -> bool:
        clean = (title or "").strip()[:120]
        if not clean:
            return False
        with self._lock:
            cur = self._conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (clean, time.time(), session_id, user_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ── Projects ─────────────────────────────────────────────────────

    def list_projects(self, user_id: str, limit: int = 10) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, path, timestamp FROM projects WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_project(self, user_id: str, project_id: str, name: str, path: str, timestamp: float | None = None):
        now = timestamp if timestamp is not None else time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO projects (id, user_id, name, path, timestamp)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, id) DO UPDATE SET
                    name = excluded.name,
                    path = excluded.path,
                    timestamp = excluded.timestamp
                """,
                (project_id, user_id, name, path, now),
            )
            # Keep top 10 most recent per user
            self._conn.execute(
                """
                DELETE FROM projects WHERE user_id = ? AND id NOT IN (
                    SELECT id FROM projects WHERE user_id = ? ORDER BY timestamp DESC LIMIT 10
                )
                """,
                (user_id, user_id),
            )
            self._conn.commit()

    def remove_project(self, user_id: str, project_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM projects WHERE user_id = ? AND id = ?", (user_id, project_id)
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ── Facts ────────────────────────────────────────────────────────

    def list_facts(self, user_id: str, scope: str | None = None) -> list[dict]:
        with self._lock:
            if scope:
                rows = self._conn.execute(
                    "SELECT id, content, scope, created_at FROM facts WHERE user_id = ? AND scope = ? ORDER BY created_at DESC",
                    (user_id, scope),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, content, scope, created_at FROM facts WHERE user_id = ? ORDER BY created_at DESC",
                    (user_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def add_fact(self, user_id: str, content: str, scope: str = "global") -> dict:
        cleaned = content.strip()
        now = time.time()
        with self._lock:
            # Avoid exact duplicate facts
            dup = self._conn.execute(
                "SELECT id, content, scope, created_at FROM facts WHERE user_id = ? AND LOWER(content) = LOWER(?) AND scope = ?",
                (user_id, cleaned, scope),
            ).fetchone()
            if dup:
                return dict(dup)
            fid = uuid.uuid4().hex
            self._conn.execute(
                "INSERT INTO facts (id, user_id, content, scope, created_at) VALUES (?, ?, ?, ?, ?)",
                (fid, user_id, cleaned, scope, now),
            )
            self._conn.commit()
            return {"id": fid, "content": cleaned, "scope": scope, "created_at": now}

    def delete_fact(self, user_id: str, fact_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM facts WHERE user_id = ? AND id = ?", (user_id, fact_id)
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ── One-time Non-Destructive JSON Migration ──────────────────────

    def migrate_from_json(self, sessions_dir: str | None = None, projects_dir: str | None = None) -> dict:
        s_dir = sessions_dir or SESSIONS_DIR
        p_dir = projects_dir or PROJECTS_DIR
        imported_sessions = 0
        imported_projects = 0

        if os.path.isdir(s_dir):
            for user_id in os.listdir(s_dir):
                user_path = os.path.join(s_dir, user_id)
                if not os.path.isdir(user_path):
                    continue
                for fname in os.listdir(user_path):
                    if not fname.endswith(".json") or fname in ("null.json", "undefined.json"):
                        continue
                    fp = os.path.join(user_path, fname)
                    try:
                        with open(fp, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        sid = data.get("id")
                        if not sid or sid in ("null", "undefined"):
                            continue
                        if self.load_session(user_id, sid) is not None:
                            continue
                        self.save_session(
                            user_id=user_id,
                            session_id=sid,
                            title=data.get("title", "New Chat"),
                            messages=data.get("messages", []),
                            attachments=data.get("attachments", []),
                            summary=data.get("summary", ""),
                            timestamp=data.get("timestamp", time.time()),
                        )
                        imported_sessions += 1
                    except Exception as e:
                        logger.warning("Failed to migrate session %s: %s", fp, e)

        if os.path.isdir(p_dir):
            for fname in os.listdir(p_dir):
                if not fname.endswith(".json"):
                    continue
                user_id = os.path.splitext(fname)[0]
                fp = os.path.join(p_dir, fname)
                try:
                    with open(fp, "r", encoding="utf-8") as f:
                        items = json.load(f)
                    if not isinstance(items, list):
                        continue
                    existing_ids = {p["id"] for p in self.list_projects(user_id, limit=100)}
                    for item in items:
                        pid = item.get("id")
                        if not pid or pid in existing_ids:
                            continue
                        self.record_project(
                            user_id=user_id,
                            project_id=pid,
                            name=item.get("name", ""),
                            path=item.get("path", ""),
                            timestamp=item.get("timestamp", time.time()),
                        )
                        imported_projects += 1
                except Exception as e:
                    logger.warning("Failed to migrate projects %s: %s", fp, e)

        if imported_sessions or imported_projects:
            logger.info("Migrated %d session(s) and %d project(s) into SQLite.", imported_sessions, imported_projects)
        return {"sessions": imported_sessions, "projects": imported_projects}
