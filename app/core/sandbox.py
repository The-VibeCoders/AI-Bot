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


def list_sandbox_dirs(work_dir: str, max_dirs: int = 200) -> list[str]:
    if not os.path.isdir(work_dir):
        return []
    base = os.path.realpath(work_dir)
    out: list[str] = []
    for root, dirs, _files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for dname in dirs:
            dp = os.path.join(root, dname)
            rel = os.path.relpath(dp, base).replace(os.sep, "/")
            out.append(rel)
            if len(out) >= max_dirs:
                return out
    return out


def create_sandbox_dir(work_dir: str, rel_path: str) -> dict:
    clean_rel = (rel_path or "").strip().strip("/\\")
    if not clean_rel:
        raise ValueError("Folder path is required")
    dp = resolve_within(work_dir, os.path.join(work_dir, clean_rel))
    if os.path.isfile(dp):
        raise ValueError("A file already exists at that path")
    os.makedirs(dp, exist_ok=True)
    return {"path": os.path.relpath(dp, os.path.realpath(work_dir)).replace(os.sep, "/")}


def rename_sandbox_entry(work_dir: str, old_path: str, new_path: str) -> dict:
    clean_old = (old_path or "").strip().strip("/\\")
    clean_new = (new_path or "").strip().strip("/\\")
    if not clean_old or not clean_new:
        raise ValueError("Both old_path and new_path are required")
    src = resolve_within(work_dir, os.path.join(work_dir, clean_old))
    dst = resolve_within(work_dir, os.path.join(work_dir, clean_new))
    base_real = os.path.realpath(work_dir)
    if src == base_real or dst == base_real:
        raise ValueError("Cannot rename the sandbox root directory")
    if not os.path.exists(src):
        raise FileNotFoundError(f"Path not found: {old_path}")
    if os.path.exists(dst):
        raise ValueError(f"Target already exists: {new_path}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.replace(src, dst)
    return {
        "old_path": os.path.relpath(src, base_real).replace(os.sep, "/"),
        "new_path": os.path.relpath(dst, base_real).replace(os.sep, "/"),
    }


def delete_sandbox_dir(work_dir: str, rel_path: str) -> dict:
    clean_rel = (rel_path or "").strip().strip("/\\")
    if not clean_rel:
        raise ValueError("Folder path is required")
    dp = resolve_within(work_dir, os.path.join(work_dir, clean_rel))
    base_real = os.path.realpath(work_dir)
    if dp == base_real:
        raise ValueError("Cannot delete sandbox root directory")
    if not os.path.isdir(dp):
        raise FileNotFoundError(f"Folder not found: {rel_path}")
    shutil.rmtree(dp)
    return {"deleted": os.path.relpath(dp, base_real).replace(os.sep, "/")}


_SCAFFOLD_TEMPLATES: dict[str, dict[str, str | None]] = {
    "web": {
        "assets": None,
        "src": None,
        "index.html": (
            '<!doctype html>\n<html lang="en">\n<head>\n'
            '  <meta charset="utf-8" />\n'
            '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
            '  <title>Sandbox Web Project</title>\n'
            '  <link rel="stylesheet" href="src/styles.css" />\n'
            '</head>\n<body>\n'
            '  <main class="card">\n'
            '    <h1>Hello from Doremon Sandbox</h1>\n'
            '    <p id="status">Edit files in <code>src/</code> or ask the Coding Agent.</p>\n'
            '    <button id="demo-btn" type="button">Test Interaction</button>\n'
            '  </main>\n'
            '  <script src="src/app.js"></script>\n'
            '</body>\n</html>\n'
        ),
        "src/styles.css": (
            '* { box-sizing: border-box; }\n'
            'body { margin: 0; min-height: 100vh; display: grid; place-items: center; '
            'font-family: system-ui, sans-serif; background: #0f0f14; color: #ececf1; padding: 20px; }\n'
            '.card { max-width: 480px; width: 100%; background: #16161d; border: 1px solid #2b2b38; '
            'border-radius: 14px; padding: 28px; text-align: center; }\n'
            'button { margin-top: 12px; padding: 10px 18px; border-radius: 8px; border: none; '
            'background: #e0a458; color: #15120d; font-weight: 600; cursor: pointer; }\n'
        ),
        "src/app.js": (
            "document.getElementById('demo-btn')?.addEventListener('click', () => {\n"
            "  const el = document.getElementById('status');\n"
            "  if (el) el.textContent = 'Interactive JS is working inside your sandbox!';\n"
            "});\n"
        ),
        "README.md": "# Sandbox Web Project\n\n- `index.html`: entry page\n- `src/styles.css`: styles\n- `src/app.js`: JavaScript logic\n- `assets/`: static assets\n",
    },
    "python": {
        "app": None,
        "tests": None,
        "app/__init__.py": "",
        "app/main.py": (
            'def greet(name: str = "world") -> str:\n'
            '    return f"Hello, {name}!"\n\n\n'
            'if __name__ == "__main__":\n'
            '    print(greet())\n'
        ),
        "tests/test_main.py": (
            "import unittest\n"
            "from app.main import greet\n\n\n"
            "class TestMain(unittest.TestCase):\n"
            "    def test_greet(self):\n"
            '        self.assertEqual(greet("Doremon"), "Hello, Doremon!")\n\n\n'
            'if __name__ == "__main__":\n'
            "    unittest.main()\n"
        ),
        "requirements.txt": "# Add Python dependencies here\n",
        "README.md": "# Sandbox Python Project\n\nRun:\n```bash\npython3 -m app.main\npython3 -m unittest discover -s tests\n```\n",
    },
    "blank": {
        "src": None,
        "README.md": "# My Sandbox Project\n\nCreated with Doremon Coding Sandbox.\n",
    },
}


def scaffold_sandbox_project(work_dir: str, template: str = "web") -> dict:
    tpl_key = (template or "web").strip().lower()
    if tpl_key not in _SCAFFOLD_TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Supported: {', '.join(sorted(_SCAFFOLD_TEMPLATES))}")
    spec = _SCAFFOLD_TEMPLATES[tpl_key]
    created: list[str] = []
    skipped: list[str] = []
    for rel_path, content in spec.items():
        if content is None:
            dp = resolve_within(work_dir, os.path.join(work_dir, rel_path))
            if not os.path.exists(dp):
                os.makedirs(dp, exist_ok=True)
                created.append(rel_path + "/")
            else:
                skipped.append(rel_path + "/")
        else:
            fp = resolve_within(work_dir, os.path.join(work_dir, rel_path))
            if os.path.exists(fp):
                skipped.append(rel_path)
                continue
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp, "w", encoding="utf-8") as fh:
                fh.write(content)
            created.append(rel_path)
    return {"template": tpl_key, "created": created, "skipped": skipped}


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


def export_sandbox_zip_bytes(work_dir: str, root_name: str = "doremon-project") -> bytes:
    safe_root = re.sub(r"[^a-zA-Z0-9._-]", "-", root_name or "doremon-project").strip("-.") or "doremon-project"
    buf = io.BytesIO()
    base = os.path.realpath(work_dir)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        wrote_any = False
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            rel_dir = os.path.relpath(root, base).replace(os.sep, "/")
            if not files and not dirs and rel_dir != ".":
                zf.writestr(f"{safe_root}/{rel_dir}/", "")
                wrote_any = True
            for fname in sorted(files):
                fp = os.path.join(root, fname)
                rel = os.path.relpath(fp, base).replace(os.sep, "/")
                try:
                    zf.write(fp, arcname=f"{safe_root}/{rel}")
                    wrote_any = True
                except OSError:
                    continue
        if not wrote_any:
            zf.writestr(f"{safe_root}/README.md", "# Empty Doremon Sandbox Project\n")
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
