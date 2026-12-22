import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
import uuid
from collections import defaultdict, deque
from urllib.parse import urlparse

from app.core.config import DB_PATH, RATE_LIMIT_RPM
from app.core.modules import ALL_MODULES


def hash_api_key(plaintext_key: str) -> str:
    return hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()


def origin_allowed(origin: str | None, allowed_origins: list[str]) -> bool:
    """Validate an HTTP Origin against a tenant's allowlist (supports exact match or '*')."""
    if not allowed_origins:
        return True
    if "*" in allowed_origins:
        return True
    if not origin:
        return False
    norm = origin.strip().rstrip("/").lower()
    for entry in allowed_origins:
        allowed = entry.strip().rstrip("/").lower()
        if norm == allowed:
            return True
        # Allow bare domain entry like "example.com" matching https://example.com
        if "://" not in allowed:
            host = (urlparse(norm).hostname or "").lower()
            if host == allowed or host.endswith(f".{allowed}"):
                return True
    return False


class RateLimiter:
    """Thread-safe sliding-window RPM rate limiter (Redis-swappable interface)."""

    def __init__(self, default_rpm: int = RATE_LIMIT_RPM):
        self.default_rpm = max(1, default_rpm)
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, rpm: int | None = None) -> tuple[bool, int]:
        limit = max(1, rpm if rpm is not None else self.default_rpm)
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._buckets[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(60.0 - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0


class TenancyStore:
    """SQLite-backed multi-tenant registry for tenants, hashed API keys, bots, and usage metering."""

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
            CREATE TABLE IF NOT EXISTS tenants (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                plan TEXT NOT NULL DEFAULT 'starter',
                allowed_modules_json TEXT NOT NULL,
                monthly_token_limit INTEGER NOT NULL DEFAULT 100000,
                monthly_image_limit INTEGER NOT NULL DEFAULT 50,
                allowed_origins_json TEXT NOT NULL DEFAULT '[]',
                rate_limit_rpm INTEGER NOT NULL DEFAULT 60,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS bots (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                name TEXT NOT NULL,
                system_prompt TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT 'llama3.2',
                greeting TEXT NOT NULL DEFAULT 'Hi! How can I help you today?',
                primary_color TEXT NOT NULL DEFAULT '#6b5bff',
                strict_rag INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS api_keys (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                key_prefix TEXT NOT NULL,
                key_hash TEXT NOT NULL UNIQUE,
                key_type TEXT NOT NULL CHECK(key_type IN ('admin', 'widget')),
                bot_id TEXT,
                name TEXT NOT NULL DEFAULT '',
                revoked INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE,
                FOREIGN KEY (bot_id) REFERENCES bots(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS usage_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                bot_id TEXT,
                event_type TEXT NOT NULL,
                units INTEGER NOT NULL DEFAULT 1,
                meta_json TEXT,
                created_at REAL NOT NULL,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS tenant_provider_keys (
                tenant_id TEXT NOT NULL,
                provider_name TEXT NOT NULL,
                provider_type TEXT NOT NULL,
                base_url TEXT,
                api_key_enc TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (tenant_id, provider_name),
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS bot_pages (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                bot_id TEXT NOT NULL,
                url TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                filename TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                chars INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                UNIQUE (bot_id, url),
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE,
                FOREIGN KEY (bot_id) REFERENCES bots(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS crawl_jobs (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                bot_id TEXT NOT NULL,
                start_url TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                pages_found INTEGER NOT NULL DEFAULT 0,
                pages_indexed INTEGER NOT NULL DEFAULT 0,
                pages_skipped INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE CASCADE,
                FOREIGN KEY (bot_id) REFERENCES bots(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_bots_tenant ON bots(tenant_id);
            CREATE INDEX IF NOT EXISTS idx_bot_pages_bot ON bot_pages(bot_id);
            CREATE INDEX IF NOT EXISTS idx_crawl_jobs_bot ON crawl_jobs(bot_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_keys_hash ON api_keys(key_hash);
            CREATE INDEX IF NOT EXISTS idx_usage_tenant_time ON usage_events(tenant_id, created_at);
            """
        )
        # Safe additive migrations for existing databases
        bot_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(bots)").fetchall()}
        migrations = (
            ("fallback_message", "TEXT NOT NULL DEFAULT ''"),
            ("blocked_topics", "TEXT NOT NULL DEFAULT ''"),
            ("max_reply_sentences", "INTEGER NOT NULL DEFAULT 0"),
        )
        for col, ddl in migrations:
            if col not in bot_cols:
                self._conn.execute(f"ALTER TABLE bots ADD COLUMN {col} {ddl}")
        self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()

    # ── Tenants ──────────────────────────────────────────────────────

    def _hydrate_tenant(self, row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "name": row["name"],
            "plan": row["plan"],
            "allowed_modules": json.loads(row["allowed_modules_json"]),
            "monthly_token_limit": row["monthly_token_limit"],
            "monthly_image_limit": row["monthly_image_limit"],
            "allowed_origins": json.loads(row["allowed_origins_json"]),
            "rate_limit_rpm": row["rate_limit_rpm"],
            "created_at": row["created_at"],
        }

    def create_tenant(
        self,
        name: str,
        plan: str = "starter",
        allowed_modules: list[str] | None = None,
        monthly_token_limit: int = 100000,
        monthly_image_limit: int = 50,
        allowed_origins: list[str] | None = None,
        rate_limit_rpm: int = 60,
    ) -> dict:
        modules = sorted(set((allowed_modules or ["chat", "rag"]) + ["chat"]) & set(ALL_MODULES))
        origins = [o.strip() for o in (allowed_origins or []) if o.strip()]
        tid = f"ten_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tenants (
                    id, name, plan, allowed_modules_json,
                    monthly_token_limit, monthly_image_limit,
                    allowed_origins_json, rate_limit_rpm, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid, name.strip(), plan, json.dumps(modules),
                    int(monthly_token_limit), int(monthly_image_limit),
                    json.dumps(origins), int(rate_limit_rpm), now,
                ),
            )
            self._conn.commit()
        return self.get_tenant(tid)

    def get_tenant(self, tenant_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tenants WHERE id = ?", (tenant_id,)).fetchone()
            return self._hydrate_tenant(row) if row else None

    def list_tenants(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM tenants ORDER BY created_at DESC").fetchall()
            return [self._hydrate_tenant(r) for r in rows]

    # ── Bots ─────────────────────────────────────────────────────────

    def create_bot(
        self,
        tenant_id: str,
        name: str,
        system_prompt: str = "",
        model: str = "llama3.2",
        greeting: str = "Hi! How can I help you today?",
        primary_color: str = "#6b5bff",
        strict_rag: bool = False,
        fallback_message: str = "",
        blocked_topics: str = "",
        max_reply_sentences: int = 0,
    ) -> dict:
        bid = f"bot_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO bots (
                    id, tenant_id, name, system_prompt, model, greeting, primary_color,
                    strict_rag, fallback_message, blocked_topics, max_reply_sentences, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bid, tenant_id, name.strip(), system_prompt, model, greeting, primary_color,
                    int(bool(strict_rag)), fallback_message or "", blocked_topics or "",
                    max(0, int(max_reply_sentences or 0)), now,
                ),
            )
            self._conn.commit()
        return self.get_bot(tenant_id, bid)

    def update_bot(self, tenant_id: str, bot_id: str, **fields) -> dict | None:
        allowed = {
            "name", "system_prompt", "model", "greeting", "primary_color",
            "strict_rag", "fallback_message", "blocked_topics", "max_reply_sentences",
        }
        updates = {}
        for k, v in fields.items():
            if k not in allowed or v is None:
                continue
            if k == "strict_rag":
                updates[k] = int(bool(v))
            elif k == "max_reply_sentences":
                updates[k] = max(0, int(v))
            elif isinstance(v, str):
                updates[k] = v.strip() if k in ("name", "model", "primary_color") else v
            else:
                updates[k] = v
        if not updates:
            return self.get_bot(tenant_id, bot_id)
        set_sql = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [bot_id, tenant_id]
        with self._lock:
            cur = self._conn.execute(f"UPDATE bots SET {set_sql} WHERE id = ? AND tenant_id = ?", params)
            self._conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_bot(tenant_id, bot_id)

    def get_bot(self, tenant_id: str, bot_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bots WHERE id = ? AND tenant_id = ?", (bot_id, tenant_id)
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["strict_rag"] = bool(item["strict_rag"])
            return item

    def list_bots(self, tenant_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM bots WHERE tenant_id = ? ORDER BY created_at DESC", (tenant_id,)
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["strict_rag"] = bool(item["strict_rag"])
                out.append(item)
            return out

    # ── Hashed API Keys ──────────────────────────────────────────────

    def create_api_key(
        self,
        tenant_id: str,
        key_type: str = "admin",
        name: str = "",
        bot_id: str | None = None,
    ) -> dict:
        if key_type not in ("admin", "widget"):
            raise ValueError("key_type must be 'admin' or 'widget'")
        if key_type == "widget" and not bot_id:
            raise ValueError("widget API keys require a bot_id")
        if bot_id and not self.get_bot(tenant_id, bot_id):
            raise ValueError("bot_id not found for this tenant")

        prefix_tag = "pk_live_" if key_type == "widget" else "sk_live_"
        plaintext = prefix_tag + secrets.token_urlsafe(24)
        key_hash = hash_api_key(plaintext)
        key_prefix = plaintext[:14]
        kid = f"key_{uuid.uuid4().hex[:12]}"
        now = time.time()

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO api_keys (id, tenant_id, key_prefix, key_hash, key_type, bot_id, name, revoked, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (kid, tenant_id, key_prefix, key_hash, key_type, bot_id, name.strip(), now),
            )
            self._conn.commit()

        # Plaintext is returned ONLY once on creation — never stored in SQLite!
        return {
            "id": kid,
            "tenant_id": tenant_id,
            "key_prefix": key_prefix,
            "key_type": key_type,
            "bot_id": bot_id,
            "name": name.strip(),
            "api_key": plaintext,
            "created_at": now,
        }

    def resolve_api_key(self, plaintext_key: str | None) -> dict | None:
        if not plaintext_key:
            return None
        key_hash = hash_api_key(plaintext_key.strip())
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ? AND revoked = 0", (key_hash,)
            ).fetchone()
            if not row:
                return None
            tenant = self.get_tenant(row["tenant_id"])
            if not tenant:
                return None
            return {
                "id": row["id"],
                "tenant_id": row["tenant_id"],
                "key_type": row["key_type"],
                "bot_id": row["bot_id"],
                "name": row["name"],
                "tenant": tenant,
            }

    def revoke_api_key(self, key_id: str, tenant_id: str | None = None) -> bool:
        with self._lock:
            if tenant_id:
                cur = self._conn.execute(
                    "UPDATE api_keys SET revoked = 1 WHERE id = ? AND tenant_id = ?", (key_id, tenant_id)
                )
            else:
                cur = self._conn.execute("UPDATE api_keys SET revoked = 1 WHERE id = ?", (key_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def list_api_keys(self, tenant_id: str) -> list[dict]:
        """Return API key metadata only (never exposes key_hash or plaintext)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, tenant_id, key_prefix, key_type, bot_id, name, revoked, created_at
                FROM api_keys
                WHERE tenant_id = ?
                ORDER BY created_at DESC
                """,
                (tenant_id,),
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["revoked"] = bool(item["revoked"])
                out.append(item)
            return out

    # ── Usage Metering & Quotas ──────────────────────────────────────

    def record_usage(
        self,
        tenant_id: str,
        event_type: str,
        units: int = 1,
        bot_id: str | None = None,
        meta: dict | None = None,
    ):
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO usage_events (tenant_id, bot_id, event_type, units, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (tenant_id, bot_id, event_type, int(units), json.dumps(meta) if meta else None, time.time()),
            )
            self._conn.commit()

    def get_usage_summary(self, tenant_id: str, bot_id: str | None = None, since_ts: float | None = None) -> dict:
        cutoff = since_ts if since_ts is not None else (time.time() - 30 * 86400)
        clauses = ["tenant_id = ?", "created_at >= ?"]
        params: list = [tenant_id, cutoff]
        if bot_id:
            clauses.append("bot_id = ?")
            params.append(bot_id)
        sql = f"SELECT event_type, SUM(units) AS total FROM usage_events WHERE {' AND '.join(clauses)} GROUP BY event_type"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        totals = {r["event_type"]: int(r["total"] or 0) for r in rows}
        return {"tenant_id": tenant_id, "bot_id": bot_id, "totals": totals}

    # ── BYOK Per-Tenant Encrypted Provider Keys ──────────────────────

    def save_tenant_provider_key(
        self,
        tenant_id: str,
        provider_name: str,
        provider_type: str,
        api_key: str,
        base_url: str | None = None,
    ) -> dict:
        from app.core.providers.key_store import _encrypt

        name = provider_name.strip().lower()
        ptype = provider_type.strip().lower()
        if not name or not api_key.strip():
            raise ValueError("provider_name and api_key are required")
        enc = _encrypt(api_key.strip())
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tenant_provider_keys (tenant_id, provider_name, provider_type, base_url, api_key_enc, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, provider_name) DO UPDATE SET
                    provider_type = excluded.provider_type,
                    base_url = excluded.base_url,
                    api_key_enc = excluded.api_key_enc,
                    updated_at = excluded.updated_at
                """,
                (tenant_id, name, ptype, (base_url or "").strip() or None, enc, now),
            )
            self._conn.commit()
        return {
            "tenant_id": tenant_id,
            "provider_name": name,
            "provider_type": ptype,
            "base_url": (base_url or "").strip() or None,
            "has_key": True,
            "updated_at": now,
        }

    def list_tenant_provider_keys(self, tenant_id: str) -> list[dict]:
        """Return BYOK provider metadata only (never exposes plaintext or ciphertext)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT tenant_id, provider_name, provider_type, base_url, updated_at
                FROM tenant_provider_keys
                WHERE tenant_id = ?
                ORDER BY provider_name ASC
                """,
                (tenant_id,),
            ).fetchall()
            return [{**dict(r), "has_key": True} for r in rows]

    def get_tenant_provider_key(self, tenant_id: str, provider_name: str) -> dict | None:
        from app.core.providers.key_store import _decrypt

        name = provider_name.strip().lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tenant_provider_keys WHERE tenant_id = ? AND provider_name = ?",
                (tenant_id, name),
            ).fetchone()
            if not row:
                return None
            return {
                "provider_name": row["provider_name"],
                "provider_type": row["provider_type"],
                "base_url": row["base_url"],
                "api_key": _decrypt(row["api_key_enc"]),
            }

    def delete_tenant_provider_key(self, tenant_id: str, provider_name: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM tenant_provider_keys WHERE tenant_id = ? AND provider_name = ?",
                (tenant_id, provider_name.strip().lower()),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ── Crawled Pages & Crawl Jobs ───────────────────────────────────

    def get_bot_page_hashes(self, tenant_id: str, bot_id: str) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT url, content_hash FROM bot_pages WHERE tenant_id = ? AND bot_id = ?",
                (tenant_id, bot_id),
            ).fetchall()
            return {r["url"]: r["content_hash"] for r in rows}

    def upsert_bot_page(
        self,
        tenant_id: str,
        bot_id: str,
        url: str,
        title: str,
        filename: str,
        content_hash: str,
        chars: int,
    ) -> dict:
        pid = f"pg_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO bot_pages (id, tenant_id, bot_id, url, title, filename, content_hash, chars, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bot_id, url) DO UPDATE SET
                    title = excluded.title,
                    filename = excluded.filename,
                    content_hash = excluded.content_hash,
                    chars = excluded.chars,
                    updated_at = excluded.updated_at
                """,
                (pid, tenant_id, bot_id, url, title, filename, content_hash, int(chars), now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM bot_pages WHERE bot_id = ? AND url = ?", (bot_id, url)
            ).fetchone()
            return dict(row)

    def list_bot_pages(self, tenant_id: str, bot_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM bot_pages WHERE tenant_id = ? AND bot_id = ? ORDER BY updated_at DESC",
                (tenant_id, bot_id),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_bot_page(self, tenant_id: str, bot_id: str, page_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bot_pages WHERE id = ? AND tenant_id = ? AND bot_id = ?",
                (page_id, tenant_id, bot_id),
            ).fetchone()
            return dict(row) if row else None

    def get_bot_page_by_url(self, tenant_id: str, bot_id: str, url: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bot_pages WHERE tenant_id = ? AND bot_id = ? AND url = ?",
                (tenant_id, bot_id, url),
            ).fetchone()
            return dict(row) if row else None

    def delete_bot_page(self, tenant_id: str, bot_id: str, page_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM bot_pages WHERE id = ? AND tenant_id = ? AND bot_id = ?",
                (page_id, tenant_id, bot_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def create_crawl_job(self, tenant_id: str, bot_id: str, start_url: str) -> dict:
        jid = f"crw_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO crawl_jobs (id, tenant_id, bot_id, start_url, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'queued', ?, ?)
                """,
                (jid, tenant_id, bot_id, start_url, now, now),
            )
            self._conn.commit()
            return self.get_crawl_job(tenant_id, bot_id, jid)

    def update_crawl_job(self, job_id: str, **fields):
        allowed = {"status", "pages_found", "pages_indexed", "pages_skipped", "error"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        updates["updated_at"] = time.time()
        set_sql = ", ".join(f"{k} = ?" for k in updates)
        with self._lock:
            self._conn.execute(f"UPDATE crawl_jobs SET {set_sql} WHERE id = ?", list(updates.values()) + [job_id])
            self._conn.commit()

    def get_crawl_job(self, tenant_id: str, bot_id: str, job_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM crawl_jobs WHERE id = ? AND tenant_id = ? AND bot_id = ?",
                (job_id, tenant_id, bot_id),
            ).fetchone()
            return dict(row) if row else None
