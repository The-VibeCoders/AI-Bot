import os
import threading

_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", "dist", "build"}

_STACK_MARKERS = {
    "pyproject.toml": "Python (pyproject.toml)",
    "requirements.txt": "Python (requirements.txt)",
    "package.json": "Node.js / JS (package.json)",
    "tsconfig.json": "TypeScript",
    "Cargo.toml": "Rust",
    "go.mod": "Go",
    "Dockerfile": "Docker",
    "docker-compose.yml": "Docker Compose",
    "Makefile": "Make",
    "pytest.ini": "pytest",
}

_ENTRYPOINT_NAMES = {
    "main.py", "app.py", "server.py", "cli.py", "manage.py",
    "index.js", "server.js", "index.ts", "main.ts", "main.go", "main.rs",
    "index.html",
}

_CACHE_LOCK = threading.Lock()
_MAP_CACHE: dict[str, tuple[tuple[int, int, int], str]] = {}


def _dir_signature(base_real: str) -> tuple[int, int, int]:
    """Fast lightweight signature (file_count, max_mtime_ns, root_mtime_ns) to invalidate cache."""
    count = 0
    max_mtime = 0
    try:
        root_mtime = os.stat(base_real).st_mtime_ns
    except OSError:
        root_mtime = 0
    for root, dirs, files in os.walk(base_real):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        count += len(files)
        try:
            mt = os.stat(root).st_mtime_ns
            if mt > max_mtime:
                max_mtime = mt
        except OSError:
            pass
        if count >= 200:
            break
    return (count, max_mtime, root_mtime)


def invalidate_project_map(work_dir: str | None = None):
    with _CACHE_LOCK:
        if work_dir:
            _MAP_CACHE.pop(os.path.realpath(work_dir), None)
        else:
            _MAP_CACHE.clear()


def build_project_map(work_dir: str, max_files: int = 80, max_chars: int = 2500) -> str:
    """Build a compact deterministic map of a workspace (cached by lightweight mtime signature)."""
    if not work_dir or not os.path.isdir(work_dir):
        return ""

    base_real = os.path.realpath(work_dir)
    sig = _dir_signature(base_real)
    with _CACHE_LOCK:
        cached = _MAP_CACHE.get(base_real)
        if cached and cached[0] == sig:
            return cached[1]

    detected_stack: list[str] = []
    entrypoints: list[str] = []
    has_tests = False
    rel_files: list[str] = []
    truncated = False

    for root, dirs, files in os.walk(base_real):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        rel_root = os.path.relpath(root, base_real)
        if rel_root == "tests" or os.path.basename(root) == "tests":
            has_tests = True

        for fname in sorted(files):
            rel = fname if rel_root == "." else os.path.join(rel_root, fname)
            if rel_root == "." and fname in _STACK_MARKERS:
                detected_stack.append(_STACK_MARKERS[fname])
            if fname in _ENTRYPOINT_NAMES and rel.count(os.sep) <= 2:
                entrypoints.append(rel)
            if len(rel_files) < max_files:
                rel_files.append(rel)
            else:
                truncated = True

    lines = [f"[Project Map: {os.path.basename(base_real) or base_real}]"]
    if detected_stack:
        lines.append(f"Stack: {', '.join(detected_stack)}")
    if entrypoints:
        lines.append(f"Entrypoints: {', '.join(entrypoints[:8])}")
    if has_tests:
        lines.append("Tests: tests/ directory detected")
    if rel_files:
        lines.append("Files:")
        for rel in rel_files:
            lines.append(f"  - {rel}")
        if truncated:
            lines.append("  ... (additional files omitted; use find_files/grep_search)")

    summary = "\n".join(lines)
    if len(summary) > max_chars:
        summary = summary[:max_chars] + "\n  ... (truncated)"

    with _CACHE_LOCK:
        _MAP_CACHE[base_real] = (sig, summary)
    return summary
