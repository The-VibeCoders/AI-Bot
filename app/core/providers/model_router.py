import math
import os
import re
import sqlite3
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from app.core.config import DB_PATH
from app.core.providers.base import (
    AUTH_ERROR,
    MODEL_NOT_FOUND,
    NETWORK_ERROR,
    PROVIDER_UNAVAILABLE,
    RATE_LIMIT,
    TIMEOUT,
)

AUTO_MODEL_ID = "auto"

# Conservative default budgets when a provider does not return exact x-ratelimit-* headers.
# Users can override these per model via set_model_budget().
DEFAULT_CLOUD_TPM_LIMIT = 30_000
DEFAULT_CLOUD_DAILY_LIMIT = 500_000
DEFAULT_LOCAL_LIMIT = 10_000_000

_HEADER_TTL_SECONDS = 120.0

# Cooldown defaults (seconds) keyed by classified error code
_DEFAULT_COOLDOWNS = {
    RATE_LIMIT: 60.0,
    PROVIDER_UNAVAILABLE: 30.0,
    NETWORK_ERROR: 45.0,
    TIMEOUT: 45.0,
    AUTH_ERROR: 600.0,
    MODEL_NOT_FOUND: 1800.0,
}

_RETRY_IN_RE = re.compile(
    r"(?:try again in|retry[- ]after[:\s]+|wait\s+)\s*(?:(\d+)\s*h(?:ours?)?\s*)?(?:(\d+)\s*m(?:in(?:utes?)?)?\s*)?(?:(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:onds?)?)?)?)?",
    re.IGNORECASE,
)


def _utc_day(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc).strftime("%Y-%m-%d")


def parse_retry_after_seconds(error_msg: str | None, error_code: str = RATE_LIMIT) -> float:
    """Extract retry/reset duration from a provider error string, with safe defaults."""
    msg = error_msg or ""
    low = msg.lower()
    m = _RETRY_IN_RE.search(msg)
    if m and any(m.groups()):
        hours = float(m.group(1) or 0)
        mins = float(m.group(2) or 0)
        secs = float(m.group(3) or 0)
        total = hours * 3600.0 + mins * 60.0 + secs
        if total > 0:
            return min(total, 3600.0)

    if error_code == RATE_LIMIT and any(t in low for t in ("daily", "per day", "quota exceeded", "tpd", "rpd")):
        return 900.0  # 15m cooldown for exhausted daily quota
    return _DEFAULT_COOLDOWNS.get(error_code, 30.0)


def _is_local_model(model_id: str) -> bool:
    return ":" not in model_id


def estimate_tokens(text: str | None) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


class ModelRouter:
    """Tracks per-model availability, cooldowns, response rate-limit headers, and remaining tokens."""

    def __init__(self, db_path: str | None = None, time_fn=None):
        self.db_path = db_path or DB_PATH
        self._now = time_fn or time.time
        self._lock = threading.RLock()
        self._minute_buckets: dict[str, deque[tuple[float, int]]] = defaultdict(deque)
        self._state: dict[str, dict] = {}
        self._budgets: dict[str, dict] = {}
        self._conn = None
        if self.db_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            with self._lock:
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS model_token_stats (
                        model_id TEXT PRIMARY KEY,
                        day_key TEXT NOT NULL,
                        tokens_used_day INTEGER NOT NULL DEFAULT 0,
                        tpm_limit INTEGER,
                        daily_limit INTEGER,
                        success_count INTEGER NOT NULL DEFAULT 0,
                        error_count INTEGER NOT NULL DEFAULT 0,
                        last_latency_ms REAL NOT NULL DEFAULT 0,
                        cooldown_until REAL NOT NULL DEFAULT 0,
                        last_error_code TEXT,
                        last_error_msg TEXT,
                        updated_at REAL NOT NULL
                    )
                    """
                )
                self._conn.commit()
                self._load_persisted()

    def close(self):
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _load_persisted(self):
        today = _utc_day(self._now())
        for row in self._conn.execute("SELECT * FROM model_token_stats").fetchall():
            mid = row["model_id"]
            used_day = int(row["tokens_used_day"]) if row["day_key"] == today else 0
            self._state[mid] = {
                "day_key": today,
                "tokens_used_day": used_day,
                "success_count": int(row["success_count"]),
                "error_count": int(row["error_count"]),
                "error_streak": 0,
                "last_latency_ms": float(row["last_latency_ms"]),
                "cooldown_until": float(row["cooldown_until"]),
                "last_error_code": row["last_error_code"],
                "last_error_msg": row["last_error_msg"],
                "header_remaining_tokens": None,
                "header_limit_tokens": None,
                "header_updated_at": 0.0,
            }
            if row["tpm_limit"] is not None or row["daily_limit"] is not None:
                self._budgets[mid] = {
                    "tpm_limit": row["tpm_limit"],
                    "daily_limit": row["daily_limit"],
                }

    def _ensure_entry(self, model_id: str) -> dict:
        today = _utc_day(self._now())
        entry = self._state.get(model_id)
        if entry is None:
            entry = {
                "day_key": today,
                "tokens_used_day": 0,
                "success_count": 0,
                "error_count": 0,
                "error_streak": 0,
                "last_latency_ms": 0.0,
                "cooldown_until": 0.0,
                "last_error_code": None,
                "last_error_msg": None,
                "header_remaining_tokens": None,
                "header_limit_tokens": None,
                "header_updated_at": 0.0,
            }
            self._state[model_id] = entry
        elif entry["day_key"] != today:
            entry["day_key"] = today
            entry["tokens_used_day"] = 0
        return entry

    def _persist(self, model_id: str):
        if self._conn is None:
            return
        entry = self._state[model_id]
        budget = self._budgets.get(model_id, {})
        self._conn.execute(
            """
            INSERT INTO model_token_stats (
                model_id, day_key, tokens_used_day, tpm_limit, daily_limit,
                success_count, error_count, last_latency_ms, cooldown_until,
                last_error_code, last_error_msg, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_id) DO UPDATE SET
                day_key = excluded.day_key,
                tokens_used_day = excluded.tokens_used_day,
                tpm_limit = excluded.tpm_limit,
                daily_limit = excluded.daily_limit,
                success_count = excluded.success_count,
                error_count = excluded.error_count,
                last_latency_ms = excluded.last_latency_ms,
                cooldown_until = excluded.cooldown_until,
                last_error_code = excluded.last_error_code,
                last_error_msg = excluded.last_error_msg,
                updated_at = excluded.updated_at
            """,
            (
                model_id,
                entry["day_key"],
                int(entry["tokens_used_day"]),
                budget.get("tpm_limit"),
                budget.get("daily_limit"),
                int(entry["success_count"]),
                int(entry["error_count"]),
                float(entry["last_latency_ms"]),
                float(entry["cooldown_until"]),
                entry["last_error_code"],
                entry["last_error_msg"],
                self._now(),
            ),
        )
        self._conn.commit()

    def _prune_minute(self, model_id: str, now: float) -> int:
        q = self._minute_buckets[model_id]
        cutoff = now - 60.0
        while q and q[0][0] <= cutoff:
            q.popleft()
        return sum(tok for _, tok in q)

    def set_model_budget(self, model_id: str, tpm_limit: int | None = None, daily_limit: int | None = None):
        with self._lock:
            self._ensure_entry(model_id)
            self._budgets[model_id] = {
                "tpm_limit": int(tpm_limit) if tpm_limit is not None else None,
                "daily_limit": int(daily_limit) if daily_limit is not None else None,
            }
            self._persist(model_id)

    def record_rate_limit_headers(self, model_id: str, headers: dict | None):
        """Ingest exact provider rate-limit headers when exposed (OpenAI/Groq/Anthropic/OpenRouter)."""
        if not headers:
            return
        lower = {str(k).lower(): str(v) for k, v in headers.items()}
        rem_raw = (
            lower.get("x-ratelimit-remaining-tokens")
            or lower.get("anthropic-ratelimit-tokens-remaining")
            or lower.get("anthropic-ratelimit-input-tokens-remaining")
        )
        lim_raw = (
            lower.get("x-ratelimit-limit-tokens")
            or lower.get("anthropic-ratelimit-tokens-limit")
        )
        retry_raw = lower.get("retry-after")

        with self._lock:
            entry = self._ensure_entry(model_id)
            now = self._now()
            changed = False
            if rem_raw is not None:
                try:
                    entry["header_remaining_tokens"] = max(0, int(float(rem_raw)))
                    entry["header_updated_at"] = now
                    changed = True
                except ValueError:
                    pass
            if lim_raw is not None:
                try:
                    entry["header_limit_tokens"] = max(1, int(float(lim_raw)))
                    changed = True
                except ValueError:
                    pass
            if entry["header_remaining_tokens"] == 0 and retry_raw:
                try:
                    wait = max(1.0, min(float(retry_raw), 3600.0))
                    entry["cooldown_until"] = max(entry["cooldown_until"], now + wait)
                    changed = True
                except ValueError:
                    pass
            if changed:
                self._persist(model_id)

    def record_success(
        self,
        model_id: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: float = 0.0,
    ):
        total = max(0, int(prompt_tokens) + int(completion_tokens))
        with self._lock:
            now = self._now()
            entry = self._ensure_entry(model_id)
            entry["success_count"] += 1
            entry["tokens_used_day"] += total
            # Smooth latency estimate (EMA) so one spike doesn't distort rankings
            if latency_ms > 0:
                prev_lat = entry["last_latency_ms"]
                entry["last_latency_ms"] = round((prev_lat * 0.6 + float(latency_ms) * 0.4) if prev_lat > 0 else float(latency_ms), 1)
            entry["error_streak"] = 0
            entry["cooldown_until"] = 0.0
            entry["last_error_code"] = None
            entry["last_error_msg"] = None
            if total > 0:
                self._minute_buckets[model_id].append((now, total))
                self._prune_minute(model_id, now)
            self._persist(model_id)

    def record_failure(self, model_id: str, error_code: str, error_msg: str = ""):
        with self._lock:
            now = self._now()
            entry = self._ensure_entry(model_id)
            entry["error_count"] += 1
            streak = int(entry.get("error_streak", 0)) + 1
            entry["error_streak"] = streak
            entry["last_error_code"] = error_code
            entry["last_error_msg"] = (error_msg or "")[:240]
            base_wait = parse_retry_after_seconds(error_msg, error_code)
            # Exponential backoff on repeated consecutive failures (capped at 30m)
            wait = min(1800.0, base_wait * (2 ** min(streak - 1, 4)))
            entry["cooldown_until"] = max(entry["cooldown_until"], now + wait)
            if error_code == RATE_LIMIT and entry.get("header_remaining_tokens") is not None:
                entry["header_remaining_tokens"] = 0
                entry["header_updated_at"] = now
            self._persist(model_id)

    def reset_cooldown(self, model_id: str | None = None):
        with self._lock:
            targets = [model_id] if model_id else list(self._state.keys())
            for mid in targets:
                if mid in self._state:
                    self._state[mid]["cooldown_until"] = 0.0
                    self._state[mid]["error_streak"] = 0
                    self._state[mid]["last_error_code"] = None
                    self._state[mid]["last_error_msg"] = None
                    self._persist(mid)

    def get_model_status(self, model_id: str) -> dict:
        with self._lock:
            now = self._now()
            entry = self._ensure_entry(model_id)
            used_1m = self._prune_minute(model_id, now)
            used_day = entry["tokens_used_day"]
            is_local = _is_local_model(model_id)
            budget = self._budgets.get(model_id, {})

            if is_local and budget.get("tpm_limit") is None and budget.get("daily_limit") is None:
                tpm_limit = DEFAULT_LOCAL_LIMIT
                daily_limit = DEFAULT_LOCAL_LIMIT
                rem_tokens = DEFAULT_LOCAL_LIMIT
                limit_tokens = DEFAULT_LOCAL_LIMIT
                source = "unlimited"
            else:
                tpm_limit = budget.get("tpm_limit") or DEFAULT_CLOUD_TPM_LIMIT
                daily_limit = budget.get("daily_limit") or DEFAULT_CLOUD_DAILY_LIMIT
                rem_tpm = max(0, tpm_limit - used_1m)
                rem_day = max(0, daily_limit - used_day)
                rem_tokens = min(rem_tpm, rem_day)
                limit_tokens = min(tpm_limit, daily_limit)
                source = "tracked"

                # Prefer exact provider rate-limit header if recent
                if (
                    entry["header_remaining_tokens"] is not None
                    and (now - entry["header_updated_at"]) <= _HEADER_TTL_SECONDS
                ):
                    rem_tokens = entry["header_remaining_tokens"]
                    if entry["header_limit_tokens"]:
                        limit_tokens = entry["header_limit_tokens"]
                    source = "header"

            cooldown_left = max(0, int(math.ceil(entry["cooldown_until"] - now)))
            available = cooldown_left == 0 and (source == "unlimited" or rem_tokens > 0)

            return {
                "model_id": model_id,
                "available": available,
                "cooldown_seconds": cooldown_left,
                "remaining_tokens": rem_tokens,
                "limit_tokens": limit_tokens,
                "tpm_limit": tpm_limit,
                "daily_limit": daily_limit,
                "source": source,
                "used_1m": used_1m,
                "used_today": used_day,
                "success_count": entry["success_count"],
                "error_count": entry["error_count"],
                "last_latency_ms": entry["last_latency_ms"],
                "last_error_code": entry["last_error_code"],
                "last_error_msg": entry["last_error_msg"],
            }

    def get_all_statuses(self, model_ids: list[str]) -> list[dict]:
        return [self.get_model_status(mid) for mid in model_ids]

    def rank_candidates(
        self,
        candidates: list[str],
        needed_tokens: int = 512,
        requires_vision: bool = False,
        requires_tools: bool = False,
        task_type: str = "chat",
        provider_manager=None,
        exclude: set[str] | None = None,
    ) -> list[dict]:
        """Rank candidate models by availability, remaining tokens, latency, reliability, and task fit."""
        excluded = exclude or set()
        scored = []
        fallback_tight = []
        task = (task_type or "chat").strip().lower()
        need_tools = requires_tools or task == "coding"
        need_vis = requires_vision or task == "vision"

        for mid in candidates:
            if not mid or mid == AUTO_MODEL_ID or mid in excluded:
                continue
            status = self.get_model_status(mid)
            if status["cooldown_seconds"] > 0:
                continue

            supports_vision = False
            supports_tools = False
            supports_pdf = False
            if provider_manager is not None:
                try:
                    p = provider_manager.get_provider(mid)
                    supports_pdf = bool(getattr(p, "supports_native_pdf", False))
                    supports_vision = bool(getattr(p, "supports_vision", False) or supports_pdf)
                    supports_tools = bool(getattr(p, "supports_native_tools", False))
                except Exception:
                    continue

            if need_vis and not supports_vision:
                continue

            # Token availability score (0.0 -> 1.0)
            rem = status["remaining_tokens"]
            lim = max(1, status["limit_tokens"])
            if status["source"] == "unlimited":
                token_score = 0.85
            else:
                token_score = min(1.0, rem / lim)

            # Latency score: 1.0 at <=500ms, smoothly down to 0.2 at >=8000ms (0.7 neutral if unmeasured)
            lat = float(status.get("last_latency_ms") or 0.0)
            if lat <= 0:
                latency_score = 0.70
            elif lat <= 500:
                latency_score = 1.0
            else:
                latency_score = max(0.20, 1.0 - (lat - 500.0) / 9375.0)

            total_calls = status["success_count"] + status["error_count"]
            reliability = (status["success_count"] + 1) / (total_calls + 2)
            tool_bonus = 0.14 if (need_tools and supports_tools) else 0.0
            coding_name_bonus = 0.08 if (task == "coding" and any(k in mid.lower() for k in ("coder", "code", "sonnet", "gpt-4", "llama-3.3", "qwen2.5"))) else 0.0
            pdf_bonus = 0.12 if (task == "pdf" and supports_pdf) else 0.0
            header_bonus = 0.05 if status["source"] == "header" else 0.0

            score = (
                (token_score * 0.50)
                + (latency_score * 0.20)
                + (reliability * 0.20)
                + tool_bonus
                + coding_name_bonus
                + pdf_bonus
                + header_bonus
            )

            item = {
                "model_id": mid,
                "score": round(score, 4),
                "status": status,
                "supports_vision": supports_vision,
                "supports_tools": supports_tools,
                "supports_pdf": supports_pdf,
            }
            if status["source"] != "unlimited" and rem < needed_tokens:
                fallback_tight.append(item)
            else:
                scored.append(item)

        scored.sort(key=lambda x: (x["score"], x["status"]["remaining_tokens"]), reverse=True)
        fallback_tight.sort(key=lambda x: x["status"]["remaining_tokens"], reverse=True)
        return scored if scored else fallback_tight

    def select_best(
        self,
        candidates: list[str],
        needed_tokens: int = 512,
        requires_vision: bool = False,
        requires_tools: bool = False,
        task_type: str = "chat",
        provider_manager=None,
        exclude: set[str] | None = None,
    ) -> dict | None:
        ranked = self.rank_candidates(
            candidates=candidates,
            needed_tokens=needed_tokens,
            requires_vision=requires_vision,
            requires_tools=requires_tools,
            task_type=task_type,
            provider_manager=provider_manager,
            exclude=exclude,
        )
        return ranked[0] if ranked else None
