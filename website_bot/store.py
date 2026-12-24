import json
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid

from website_bot.auth import hash_password, hash_secret, verify_password
from website_bot.config import (
    ADMIN_SESSION_HOURS,
    DB_PATH,
    DEFAULT_DAILY_MSG_LIMIT,
    DEFAULT_FALLBACK_MESSAGE,
    DEFAULT_GREETING,
    DEFAULT_REFUSAL_MESSAGE,
    DEFAULT_RETENTION_DAYS,
    MAX_INPUT_CHARS,
)

_ALLOWED_CATEGORIES = {"client", "job", "inquiry"}
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{3,8}$")


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "bot").lower()).strip("-")[:48]
    return slug or f"bot-{uuid.uuid4().hex[:6]}"


def _clean_color(color: str | None) -> str:
    c = (color or "").strip()
    return c if _HEX_COLOR_RE.match(c) else "#2563eb"


def _clean_origins(origins: list[str] | None) -> list[str]:
    out: list[str] = []
    for raw in origins or []:
        item = (raw or "").strip().rstrip("/").lower()
        if item and item not in out:
            out.append(item)
    return out


class WebsiteBotStore:
    """Minimal, isolated SQLite store for website inquiry bots."""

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
            CREATE TABLE IF NOT EXISTS admins (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS admin_sessions (
                token_hash TEXT PRIMARY KEY,
                admin_id TEXT NOT NULL,
                csrf_token TEXT NOT NULL,
                expires_at REAL NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY (admin_id) REFERENCES admins(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS bots (
                id TEXT PRIMARY KEY,
                slug TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                company_name TEXT NOT NULL DEFAULT '',
                public_contact_text TEXT NOT NULL DEFAULT '',
                public_contact_url TEXT NOT NULL DEFAULT '',
                greeting TEXT NOT NULL,
                refusal_message TEXT NOT NULL,
                fallback_message TEXT NOT NULL,
                primary_color TEXT NOT NULL DEFAULT '#2563eb',
                allowed_origins_json TEXT NOT NULL DEFAULT '[]',
                key_prefix TEXT NOT NULL,
                key_hash TEXT NOT NULL UNIQUE,
                enabled INTEGER NOT NULL DEFAULT 1,
                daily_msg_limit INTEGER NOT NULL DEFAULT 500,
                max_input_chars INTEGER NOT NULL DEFAULT 1500,
                retention_days INTEGER NOT NULL DEFAULT 30,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS bot_knowledge (
                id TEXT PRIMARY KEY,
                bot_id TEXT NOT NULL,
                category TEXT NOT NULL CHECK(category IN ('client', 'job', 'inquiry')),
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                approved INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL,
                FOREIGN KEY (bot_id) REFERENCES bots(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS bot_conversations (
                id TEXT PRIMARY KEY,
                bot_id TEXT NOT NULL,
                visitor_session_id TEXT NOT NULL,
                ip_hash TEXT NOT NULL DEFAULT '',
                intent_tag TEXT NOT NULL DEFAULT 'inquiry',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                UNIQUE (bot_id, visitor_session_id),
                FOREIGN KEY (bot_id) REFERENCES bots(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS bot_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                bot_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                intent TEXT NOT NULL DEFAULT 'inquiry',
                refused INTEGER NOT NULL DEFAULT 0,
                tokens_used INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES bot_conversations(id) ON DELETE CASCADE,
                FOREIGN KEY (bot_id) REFERENCES bots(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                target_id TEXT,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_knowledge_bot ON bot_knowledge(bot_id);
            CREATE INDEX IF NOT EXISTS idx_conv_bot ON bot_conversations(bot_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_msg_bot_time ON bot_messages(bot_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_msg_conv ON bot_messages(conversation_id, id ASC);
            """
        )
        self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()

    # ── Admins & Sessions ────────────────────────────────────────────

    def has_admins(self) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM admins").fetchone()
            return bool(row and row["c"] > 0)

    def create_admin(self, email: str, password: str) -> dict:
        clean_email = (email or "").strip().lower()
        if not clean_email or "@" not in clean_email:
            raise ValueError("Valid email is required")
        if len(password or "") < 10:
            raise ValueError("Password must be at least 10 characters")
        aid = f"adm_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO admins (id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (aid, clean_email, hash_password(password), now),
            )
            self._conn.commit()
        return {"id": aid, "email": clean_email, "created_at": now}

    def authenticate_admin(self, email: str, password: str) -> dict | None:
        clean_email = (email or "").strip().lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM admins WHERE email = ?", (clean_email,)
            ).fetchone()
        if not row or not verify_password(password or "", row["password_hash"]):
            return None
        return {"id": row["id"], "email": row["email"]}

    def create_admin_session(self, admin_id: str) -> dict:
        raw_token = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(24)
        now = time.time()
        exp = now + ADMIN_SESSION_HOURS * 3600
        with self._lock:
            self._conn.execute(
                "INSERT INTO admin_sessions (token_hash, admin_id, csrf_token, expires_at, created_at) VALUES (?, ?, ?, ?, ?)",
                (hash_secret(raw_token), admin_id, csrf_token, exp, now),
            )
            self._conn.commit()
        return {"token": raw_token, "csrf_token": csrf_token, "expires_at": exp}

    def resolve_admin_session(self, raw_token: str | None) -> dict | None:
        if not raw_token:
            return None
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT s.csrf_token, s.expires_at, a.id AS admin_id, a.email
                FROM admin_sessions s
                JOIN admins a ON a.id = s.admin_id
                WHERE s.token_hash = ?
                """,
                (hash_secret(raw_token),),
            ).fetchone()
            if not row:
                return None
            if row["expires_at"] <= now:
                self._conn.execute("DELETE FROM admin_sessions WHERE token_hash = ?", (hash_secret(raw_token),))
                self._conn.commit()
                return None
            return {
                "admin_id": row["admin_id"],
                "email": row["email"],
                "csrf_token": row["csrf_token"],
            }

    def delete_admin_session(self, raw_token: str | None):
        if not raw_token:
            return
        with self._lock:
            self._conn.execute("DELETE FROM admin_sessions WHERE token_hash = ?", (hash_secret(raw_token),))
            self._conn.commit()

    # ── Audit Logs ───────────────────────────────────────────────────

    def record_audit(self, actor: str, action: str, target_id: str | None = None, meta: dict | None = None):
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit_logs (actor, action, target_id, meta_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (actor, action, target_id, json.dumps(meta or {}), time.time()),
            )
            self._conn.commit()

    def list_audit_logs(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, actor, action, target_id, meta_json, created_at FROM audit_logs ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
        out = []
        for r in rows:
            out.append({
                "id": r["id"],
                "actor": r["actor"],
                "action": r["action"],
                "target_id": r["target_id"],
                "meta": json.loads(r["meta_json"] or "{}"),
                "created_at": r["created_at"],
            })
        return out

    # ── Bots ─────────────────────────────────────────────────────────

    def _row_to_bot(self, row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "slug": row["slug"],
            "name": row["name"],
            "company_name": row["company_name"],
            "public_contact_text": row["public_contact_text"],
            "public_contact_url": row["public_contact_url"],
            "greeting": row["greeting"],
            "refusal_message": row["refusal_message"],
            "fallback_message": row["fallback_message"],
            "primary_color": row["primary_color"],
            "allowed_origins": json.loads(row["allowed_origins_json"] or "[]"),
            "key_prefix": row["key_prefix"],
            "enabled": bool(row["enabled"]),
            "daily_msg_limit": row["daily_msg_limit"],
            "max_input_chars": row["max_input_chars"],
            "retention_days": row["retention_days"],
            "created_at": row["created_at"],
        }

    def _new_widget_key(self) -> tuple[str, str, str]:
        raw = f"pk_live_{secrets.token_urlsafe(24)}"
        return raw, raw[:14], hash_secret(raw)

    def create_bot(
        self,
        name: str,
        company_name: str = "",
        public_contact_text: str = "",
        public_contact_url: str = "",
        greeting: str = "",
        refusal_message: str = "",
        fallback_message: str = "",
        primary_color: str = "#2563eb",
        allowed_origins: list[str] | None = None,
        daily_msg_limit: int = DEFAULT_DAILY_MSG_LIMIT,
        max_input_chars: int = MAX_INPUT_CHARS,
        retention_days: int = DEFAULT_RETENTION_DAYS,
    ) -> dict:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Bot name is required")
        bot_id = f"bot_{uuid.uuid4().hex[:12]}"
        base_slug = _slugify(company_name or clean_name)
        slug = base_slug
        raw_key, prefix, key_hash = self._new_widget_key()
        now = time.time()

        with self._lock:
            counter = 1
            while self._conn.execute("SELECT 1 FROM bots WHERE slug = ?", (slug,)).fetchone():
                counter += 1
                slug = f"{base_slug}-{counter}"
            self._conn.execute(
                """
                INSERT INTO bots (
                    id, slug, name, company_name, public_contact_text, public_contact_url,
                    greeting, refusal_message, fallback_message, primary_color,
                    allowed_origins_json, key_prefix, key_hash, enabled,
                    daily_msg_limit, max_input_chars, retention_days, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (
                    bot_id,
                    slug,
                    clean_name[:80],
                    (company_name or clean_name).strip()[:80],
                    (public_contact_text or "").strip()[:240],
                    (public_contact_url or "").strip()[:300],
                    (greeting or DEFAULT_GREETING).strip()[:300],
                    (refusal_message or DEFAULT_REFUSAL_MESSAGE).strip()[:400],
                    (fallback_message or DEFAULT_FALLBACK_MESSAGE).strip()[:400],
                    _clean_color(primary_color),
                    json.dumps(_clean_origins(allowed_origins)),
                    prefix,
                    key_hash,
                    max(1, int(daily_msg_limit or DEFAULT_DAILY_MSG_LIMIT)),
                    max(100, min(int(max_input_chars or MAX_INPUT_CHARS), 4000)),
                    max(1, min(int(retention_days or DEFAULT_RETENTION_DAYS), 365)),
                    now,
                ),
            )
            self._conn.commit()
            bot = self.get_bot(bot_id)
        bot["widget_key"] = raw_key
        return bot

    def get_bot(self, bot_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM bots WHERE id = ?", (bot_id,)).fetchone()
            return self._row_to_bot(row) if row else None

    def get_bot_by_slug(self, slug: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM bots WHERE slug = ?", ((slug or "").strip().lower(),)).fetchone()
            return self._row_to_bot(row) if row else None

    def get_bot_by_widget_key(self, raw_key: str | None) -> dict | None:
        if not raw_key or not raw_key.startswith("pk_live_"):
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bots WHERE key_hash = ?", (hash_secret(raw_key.strip()),)
            ).fetchone()
            return self._row_to_bot(row) if row else None

    def list_bots(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM bots ORDER BY created_at DESC").fetchall()
            return [self._row_to_bot(r) for r in rows]

    def list_all_enabled_origins(self) -> list[str]:
        origins: list[str] = []
        with self._lock:
            rows = self._conn.execute("SELECT allowed_origins_json FROM bots WHERE enabled = 1").fetchall()
        for r in rows:
            for o in json.loads(r["allowed_origins_json"] or "[]"):
                if o not in origins:
                    origins.append(o)
        return origins

    def update_bot(self, bot_id: str, **fields) -> dict | None:
        updates: dict = {}
        str_caps = {
            "name": 80,
            "company_name": 80,
            "public_contact_text": 240,
            "public_contact_url": 300,
            "greeting": 300,
            "refusal_message": 400,
            "fallback_message": 400,
        }
        for col, cap in str_caps.items():
            if col in fields and fields[col] is not None:
                updates[col] = str(fields[col]).strip()[:cap]
        if "primary_color" in fields and fields["primary_color"] is not None:
            updates["primary_color"] = _clean_color(fields["primary_color"])
        if "allowed_origins" in fields and fields["allowed_origins"] is not None:
            updates["allowed_origins_json"] = json.dumps(_clean_origins(fields["allowed_origins"]))
        if "enabled" in fields and fields["enabled"] is not None:
            updates["enabled"] = 1 if fields["enabled"] else 0
        if "daily_msg_limit" in fields and fields["daily_msg_limit"] is not None:
            updates["daily_msg_limit"] = max(1, int(fields["daily_msg_limit"]))
        if "max_input_chars" in fields and fields["max_input_chars"] is not None:
            updates["max_input_chars"] = max(100, min(int(fields["max_input_chars"]), 4000))
        if "retention_days" in fields and fields["retention_days"] is not None:
            updates["retention_days"] = max(1, min(int(fields["retention_days"]), 365))

        if not updates:
            return self.get_bot(bot_id)
        cols = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [bot_id]
        with self._lock:
            cur = self._conn.execute(f"UPDATE bots SET {cols} WHERE id = ?", params)
            self._conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_bot(bot_id)

    def rotate_widget_key(self, bot_id: str) -> dict | None:
        raw_key, prefix, key_hash = self._new_widget_key()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE bots SET key_prefix = ?, key_hash = ? WHERE id = ?",
                (prefix, key_hash, bot_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
        return {"bot_id": bot_id, "key_prefix": prefix, "widget_key": raw_key}

    def delete_bot(self, bot_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM bots WHERE id = ?", (bot_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ── Approved Knowledge (client | job | inquiry) ──────────────────

    def add_knowledge(self, bot_id: str, category: str, title: str, content: str, approved: bool = True) -> dict:
        cat = (category or "inquiry").strip().lower()
        if cat not in _ALLOWED_CATEGORIES:
            raise ValueError("category must be one of: client, job, inquiry")
        clean_title = (title or "").strip()[:160]
        clean_content = (content or "").strip()[:8000]
        if not clean_title or not clean_content:
            raise ValueError("Both title and content are required")
        item_id = f"kn_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO bot_knowledge (id, bot_id, category, title, content, approved, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (item_id, bot_id, cat, clean_title, clean_content, 1 if approved else 0, now),
            )
            self._conn.commit()
        return {
            "id": item_id,
            "bot_id": bot_id,
            "category": cat,
            "title": clean_title,
            "content": clean_content,
            "approved": bool(approved),
            "updated_at": now,
        }

    def list_knowledge(self, bot_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, bot_id, category, title, content, approved, updated_at FROM bot_knowledge WHERE bot_id = ? ORDER BY updated_at DESC",
                (bot_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "bot_id": r["bot_id"],
                "category": r["category"],
                "title": r["title"],
                "content": r["content"],
                "approved": bool(r["approved"]),
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def update_knowledge(self, bot_id: str, item_id: str, **fields) -> dict | None:
        updates: dict = {}
        if "category" in fields and fields["category"] is not None:
            cat = str(fields["category"]).strip().lower()
            if cat not in _ALLOWED_CATEGORIES:
                raise ValueError("category must be one of: client, job, inquiry")
            updates["category"] = cat
        if "title" in fields and fields["title"] is not None:
            updates["title"] = str(fields["title"]).strip()[:160]
        if "content" in fields and fields["content"] is not None:
            updates["content"] = str(fields["content"]).strip()[:8000]
        if "approved" in fields and fields["approved"] is not None:
            updates["approved"] = 1 if fields["approved"] else 0
        if not updates:
            return None
        updates["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [item_id, bot_id]
        with self._lock:
            cur = self._conn.execute(f"UPDATE bot_knowledge SET {cols} WHERE id = ? AND bot_id = ?", params)
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT id, bot_id, category, title, content, approved, updated_at FROM bot_knowledge WHERE id = ?",
                (item_id,),
            ).fetchone()
        return {
            "id": row["id"],
            "bot_id": row["bot_id"],
            "category": row["category"],
            "title": row["title"],
            "content": row["content"],
            "approved": bool(row["approved"]),
            "updated_at": row["updated_at"],
        }

    def delete_knowledge(self, bot_id: str, item_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM bot_knowledge WHERE id = ? AND bot_id = ?", (item_id, bot_id)
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ── Conversations & Usage ────────────────────────────────────────

    def count_messages_last_24h(self, bot_id: str) -> int:
        cutoff = time.time() - 86400.0
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM bot_messages WHERE bot_id = ? AND role = 'user' AND created_at >= ?",
                (bot_id, cutoff),
            ).fetchone()
            return int(row["c"]) if row else 0

    def get_or_create_conversation(self, bot_id: str, visitor_session_id: str, ip_hash: str, intent_tag: str) -> str:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM bot_conversations WHERE bot_id = ? AND visitor_session_id = ?",
                (bot_id, visitor_session_id),
            ).fetchone()
            if row:
                self._conn.execute(
                    "UPDATE bot_conversations SET updated_at = ?, intent_tag = ? WHERE id = ?",
                    (now, intent_tag, row["id"]),
                )
                self._conn.commit()
                return row["id"]
            conv_id = f"conv_{uuid.uuid4().hex[:14]}"
            self._conn.execute(
                "INSERT INTO bot_conversations (id, bot_id, visitor_session_id, ip_hash, intent_tag, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (conv_id, bot_id, visitor_session_id, ip_hash, intent_tag, now, now),
            )
            self._conn.commit()
            return conv_id

    def get_recent_messages(self, conversation_id: str, limit: int = 12) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content FROM bot_messages WHERE conversation_id = ? AND refused = 0 ORDER BY id DESC LIMIT ?",
                (conversation_id, max(1, limit)),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def record_turn(
        self,
        bot_id: str,
        conversation_id: str,
        user_msg: str,
        assistant_msg: str,
        intent: str,
        refused: bool,
        tokens_used: int = 0,
    ):
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO bot_messages (conversation_id, bot_id, role, content, intent, refused, tokens_used, created_at) VALUES (?, ?, 'user', ?, ?, ?, 0, ?)",
                (conversation_id, bot_id, user_msg, intent, 1 if refused else 0, now),
            )
            self._conn.execute(
                "INSERT INTO bot_messages (conversation_id, bot_id, role, content, intent, refused, tokens_used, created_at) VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?)",
                (conversation_id, bot_id, assistant_msg, intent, 1 if refused else 0, max(0, int(tokens_used)), now),
            )
            self._conn.execute(
                "UPDATE bot_conversations SET updated_at = ? WHERE id = ?", (now, conversation_id)
            )
            self._conn.commit()

    def list_conversations(self, bot_id: str, limit: int = 40) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, intent_tag, created_at, updated_at FROM bot_conversations WHERE bot_id = ? ORDER BY updated_at DESC LIMIT ?",
                (bot_id, max(1, min(limit, 100))),
            ).fetchall()
            out = []
            for r in rows:
                msgs = self._conn.execute(
                    "SELECT role, content, intent, refused, created_at FROM bot_messages WHERE conversation_id = ? ORDER BY id ASC",
                    (r["id"],),
                ).fetchall()
                out.append({
                    "id": r["id"],
                    "intent_tag": r["intent_tag"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                    "messages": [dict(m) for m in msgs],
                })
            return out

    def delete_conversation(self, bot_id: str, conv_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM bot_conversations WHERE id = ? AND bot_id = ?", (conv_id, bot_id)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def prune_expired_conversations(self) -> int:
        now = time.time()
        removed = 0
        with self._lock:
            bots = self._conn.execute("SELECT id, retention_days FROM bots").fetchall()
            for b in bots:
                cutoff = now - max(1, int(b["retention_days"])) * 86400.0
                cur = self._conn.execute(
                    "DELETE FROM bot_conversations WHERE bot_id = ? AND updated_at < ?",
                    (b["id"], cutoff),
                )
                removed += cur.rowcount
            self._conn.execute("DELETE FROM admin_sessions WHERE expires_at <= ?", (now,))
            self._conn.commit()
        return removed
