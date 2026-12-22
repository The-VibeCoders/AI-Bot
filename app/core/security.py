import os
import re

from app.core.config import LOCAL_USER

_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def get_current_user_id() -> str:
    return LOCAL_USER


def is_valid_session_id(session_id: str | None) -> bool:
    if not session_id or session_id in ("null", "undefined"):
        return False
    return bool(_SESSION_ID_RE.match(session_id))


def safe_filename(filename: str | None) -> str:
    """Return a clean basename free of directory separators and traversal tokens."""
    if not filename:
        raise ValueError("Filename is required")
    # Handle both POSIX and Windows separators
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
