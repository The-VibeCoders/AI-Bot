import io
import os
import re
import shutil
import time
import zipfile

from app.core.config import PDFS_DIR, SANDBOX_DIR, SANDBOX_TTL_HOURS, UPLOADS_DIR
from app.core.security import is_sandbox_mode, resolve_within

_SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".pytest_cache"}
_MAX_SANDBOX_FILE_BYTES = 512 * 1024  # 512 KB per file preview/edit

_BLOCKED_CMD_PATTERNS = (
    re.compile(r"\b(?:curl|wget|sudo|su|chmod|chown|env|printenv|export|ssh|scp|nc|netcat|nmap|kill|killall|pkill|mount|umount|dd|mkfs|shutdown|reboot)\b", re.IGNORECASE),
    re.compile(r"\brm\s+-[a-z]*r[a-z]*f?\s+/", re.IGNORECASE),
    re.compile(r"(?:^|\s)/(?:app|etc|proc|sys|dev|root|var|home|usr)\b"),
    re.compile(r"\.\./|\.\.\\"),
)

_SECRET_ENV_SUBSTRINGS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "DOREMON_")


def _safe_user_slug(user_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", user_id or "anon")
    return cleaned[:68] or "anon"


def get_user_uploads_dir(user_id: str) -> str:
    if not is_sandbox_mode():
        os.makedirs(UPLOADS_DIR, exist_ok=True)
        return UPLOADS_DIR
    d = resolve_within(UPLOADS_DIR, os.path.join(UPLOADS_DIR, _safe_user_slug(user_id)))
    os.makedirs(d, exist_ok=True)
    return d


def get_user_pdfs_dir(user_id: str) -> str:
    if not is_sandbox_mode():
        os.makedirs(PDFS_DIR, exist_ok=True)
        return PDFS_DIR
    d = resolve_within(PDFS_DIR, os.path.join(PDFS_DIR, _safe_user_slug(user_id)))
    os.makedirs(d, exist_ok=True)
    return d


def get_sandbox_workspace(user_id: str) -> str:
    os.makedirs(SANDBOX_DIR, exist_ok=True)
    d = resolve_within(SANDBOX_DIR, os.path.join(SANDBOX_DIR, _safe_user_slug(user_id)))
    os.makedirs(d, exist_ok=True)
    return d


def is_path_in_sandbox(work_dir: str) -> bool:
    if not work_dir:
        return False
    try:
        resolve_within(SANDBOX_DIR, work_dir)
        return True
    except ValueError:
        return False


def check_sandbox_command(command: str) -> str | None:
    """Return an error reason if command is unsafe inside the web sandbox, else None."""
    if not command or not command.strip():
        return "Shell command cannot be empty"
    for pat in _BLOCKED_CMD_PATTERNS:
        if pat.search(command):
            return "Command blocked in web sandbox (restricted system/network/escape operation)."
    return None


def build_safe_sandbox_env(work_dir: str) -> dict[str, str]:
    """Return a minimal environment with all server API keys and DOREMON_* vars stripped."""
    safe: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": work_dir,
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    # Keep harmless non-secret locale/temp vars only
    for k, v in os.environ.items():
        up = k.upper()
        if any(tok in up for tok in _SECRET_ENV_SUBSTRINGS):
            continue
        if up in ("TERM", "LC_ALL", "TZ"):
            safe[k] = v
    return safe


def list_sandbox_files(work_dir: str, max_files: int = 200) -> list[dict]:
    if not os.path.isdir(work_dir):
        return []
    base = os.path.realpath(work_dir)
    out: list[dict] = []
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for fname in sorted(files):
            fp = os.path.join(root, fname)
            rel = os.path.relpath(fp, base).replace(os.sep, "/")
            try:
                st = os.stat(fp)
            except OSError:
                continue
            out.append({"path": rel, "size_bytes": st.st_size, "timestamp": st.st_mtime})
            if len(out) >= max_files:
                return out
    return out


def read_sandbox_file(work_dir: str, rel_path: str) -> str:
    fp = resolve_within(work_dir, os.path.join(work_dir, rel_path))
    if not os.path.isfile(fp):
        raise FileNotFoundError(f"File not found: {rel_path}")
    if os.path.getsize(fp) > _MAX_SANDBOX_FILE_BYTES:
        raise ValueError("File exceeds 512 KB preview limit")
    with open(fp, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def write_sandbox_file(work_dir: str, rel_path: str, content: str) -> dict:
    clean_rel = (rel_path or "").strip().lstrip("/\\")
    if not clean_rel:
        raise ValueError("File path is required")
    data = content.encode("utf-8")
    if len(data) > _MAX_SANDBOX_FILE_BYTES:
        raise ValueError("File exceeds 512 KB write limit")
    fp = resolve_within(work_dir, os.path.join(work_dir, clean_rel))
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    with open(fp, "wb") as f:
        f.write(data)
    return {"path": os.path.relpath(fp, os.path.realpath(work_dir)).replace(os.sep, "/"), "size_bytes": len(data)}


def export_sandbox_zip_bytes(work_dir: str) -> bytes:
    buf = io.BytesIO()
    base = os.path.realpath(work_dir)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fname in sorted(files):
                fp = os.path.join(root, fname)
                rel = os.path.relpath(fp, base)
                try:
                    zf.write(fp, arcname=rel)
                except OSError:
                    continue
    return buf.getvalue()


def prune_expired_sandboxes(ttl_hours: int | None = None) -> int:
    """Delete idle sbx_* directories older than ttl_hours."""
    hours = ttl_hours if ttl_hours is not None else SANDBOX_TTL_HOURS
    cutoff = time.time() - max(1, hours) * 3600.0
    removed = 0
    for root in (SANDBOX_DIR, UPLOADS_DIR, PDFS_DIR):
        if not os.path.isdir(root):
            continue
        for entry in os.listdir(root):
            if not entry.startswith("sbx_"):
                continue
            fp = os.path.join(root, entry)
            if not os.path.isdir(fp):
                continue
            try:
                if os.stat(fp).st_mtime < cutoff:
                    shutil.rmtree(fp, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
    return removed
