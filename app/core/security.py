import os
import re
import uuid
from fastapi import Request

from app.core.config import LOCAL_USER

_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_CLIENT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


def is_sandbox_mode() -> bool:
    raw = os.getenv("DOREMON_SANDBOX_MODE")
    if raw is not None:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    from app.core import config as _cfg
    return bool(getattr(_cfg, "SANDBOX_MODE", False))


def get_current_user_id(request: Request = None) -> str:
    if not is_sandbox_mode():
        return LOCAL_USER
    raw_id = None
    if request is not None:
        raw_id = (
            request.headers.get("X-Client-ID")
            or request.query_params.get("client_id")
            or request.cookies.get("doremon_client_id")
        )
    if raw_id and _CLIENT_ID_RE.match(raw_id.strip()):
        cleaned = raw_id.strip()
        return cleaned if cleaned.startswith("sbx_") else f"sbx_{cleaned}"
    return f"sbx_anon_{uuid.uuid4().hex[:16]}"


def is_valid_session_id(session_id: str | None) -> bool:
    if not session_id or session_id in ("null", "undefined"):
        return False
    return bool(_SESSION_ID_RE.match(session_id))


def safe_filename(filename: str | None) -> str:
    """Return a clean basename free of directory separators and traversal tokens."""
    if not filename:
        raise ValueError("Filename is required")
    cleaned = os.path.basename(filename.replace("\\", "/"))
    if not cleaned or cleaned in (".", ".."):
        raise ValueError("Invalid filename")
    return cleaned


def resolve_within(base_dir: str, target_path: str) -> str:
    """Resolve target_path and ensure it stays within base_dir (symlink-safe)."""
    if not base_dir:
        raise ValueError("Allowed base directory is not set")
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(target_path)
    try:
        common = os.path.commonpath([base_real, target_real])
    except ValueError as e:
        raise ValueError("Path escapes allowed directory") from e
    if common != base_real:
        raise ValueError("Path escapes allowed directory")
    return target_real
