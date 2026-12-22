import importlib.util
import os
import platform
import shutil
import socket
import sqlite3
import subprocess
import sys

from app.core.config import BASE_DIR, DB_PATH
from app.core.modules import ALL_MODULES, MODULE_CATALOG, PRESETS, extras_for_modules, parse_enabled_modules


def _probe_nvidia_gpu() -> dict:
    if not shutil.which("nvidia-smi"):
        return {"detected": False, "name": None, "vram_gb": 0.0}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return {"detected": False, "name": None, "vram_gb": 0.0}
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        name = parts[0] if parts else "NVIDIA GPU"
        vram_mb = float(parts[1]) if len(parts) > 1 else 0.0
        return {"detected": True, "name": name, "vram_gb": round(vram_mb / 1024.0, 2)}
    except Exception:
        return {"detected": False, "name": None, "vram_gb": 0.0}


def _probe_ollama(timeout: float = 1.0) -> bool:
    try:
        import urllib.request
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _port_in_use(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex((host if host != "0.0.0.0" else "127.0.0.1", port)) == 0
    except Exception:
        return False


def detect_hardware(base_dir: str | None = None) -> dict:
    target_dir = base_dir or BASE_DIR
    disk = shutil.disk_usage(target_dir if os.path.exists(target_dir) else ".")
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "python_ok": (3, 11) <= sys.version_info[:2] < (3, 15),
        "uv_installed": shutil.which("uv") is not None,
        "git_installed": shutil.which("git") is not None,
        "ollama_cli": shutil.which("ollama") is not None,
        "ollama_running": _probe_ollama(),
        "gpu": _probe_nvidia_gpu(),
        "free_disk_gb": round(disk.free / (1024 ** 3), 1),
    }


def _is_importable(pkg: str) -> bool:
    try:
        return importlib.util.find_spec(pkg) is not None
    except (ImportError, ValueError):
        return False


def read_env_file(env_path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    if not os.path.isfile(env_path):
        return values
    with open(env_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            values[k.strip()] = v.strip()
    return values


def write_env_config(env_path: str, updates: dict[str, str]) -> dict[str, str]:
    """Safely update .env keys while preserving unrelated entries and comments."""
    lines: list[str] = []
    seen: set[str] = set()
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.read().splitlines()

    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in updates:
                new_lines.append(f"{key}={updates[key]}")
                seen.add(key)
                continue
        new_lines.append(line)

    for key, val in updates.items():
        if key not in seen:
            new_lines.append(f"{key}={val}")

    os.makedirs(os.path.dirname(os.path.abspath(env_path)), exist_ok=True)
    with open(env_path, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines) + "\n")
    return read_env_file(env_path)


def module_dependency_status(env_path: str | None = None) -> list[dict]:
    cfg_path = env_path or os.path.join(BASE_DIR, ".env")
    env_vals = read_env_file(cfg_path)
    raw_mods = env_vals.get("DOREMON_ENABLED_MODULES") or os.getenv("DOREMON_ENABLED_MODULES", "all")
    enabled = parse_enabled_modules(raw_mods)

    out = []
    for mid in ALL_MODULES:
        info = MODULE_CATALOG[mid]
        missing = [pkg for pkg in info["imports"] if not _is_importable(pkg)]
        out.append({
            "id": mid,
            "label": info["label"],
            "description": info["description"],
            "extra": info["extra"],
            "enabled": mid in enabled,
            "installed": len(missing) == 0,
            "missing_imports": missing,
            "requires_gpu": info["requires_gpu"],
            "required": info["required"],
        })
    return out


def install_extras_for_modules(modules: list[str] | tuple[str, ...], base_dir: str | None = None) -> bool:
    """Install pip/uv extras required for the chosen module list."""
    target_dir = base_dir or BASE_DIR
    extras = extras_for_modules(modules)
    spec = f".[{','.join(extras)}]" if extras else "."
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "-e", spec]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-e", spec]
    try:
        subprocess.check_call(cmd, cwd=target_dir)
        return True
    except subprocess.CalledProcessError:
        return False


def resolve_preset_modules(preset: str | None = None, modules_csv: str | None = None) -> list[str]:
    if modules_csv:
        chosen = [m.strip().lower() for m in modules_csv.split(",") if m.strip()]
        ordered = ["chat"] + [m for m in chosen if m in ALL_MODULES and m != "chat"]
        return ordered
    if preset:
        key = preset.strip().lower()
        if key not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from: {', '.join(PRESETS)}")
        return list(PRESETS[key])
    return list(PRESETS["website-bot"])


def run_doctor(base_dir: str | None = None, env_path: str | None = None, db_path: str | None = None, port: int = 8000) -> dict:
    root = base_dir or BASE_DIR
    cfg = env_path or os.path.join(root, ".env")
    sqlite_path = db_path or os.path.join(root, "data", "doremon.db")
    hw = detect_hardware(root)
    mods = module_dependency_status(cfg)
    checks: list[dict] = []

    def add(name: str, status: str, detail: str, fix: str | None = None):
        checks.append({"name": name, "status": status, "detail": detail, "fix": fix})

    add(
        "python",
        "ok" if hw["python_ok"] else "warn",
        f"Python {hw['python']} ({hw['os']} {hw['arch']})",
        None if hw["python_ok"] else "Python 3.11-3.14 is recommended (3.13 best for wheels).",
    )
    add(
        "disk",
        "ok" if hw["free_disk_gb"] >= 2.0 else "warn",
        f"{hw['free_disk_gb']} GB free",
        None if hw["free_disk_gb"] >= 2.0 else "Free up at least 2 GB (8+ GB if enabling images).",
    )
    add(
        "gpu",
        "ok" if hw["gpu"]["detected"] else "info",
        f"{hw['gpu']['name']} ({hw['gpu']['vram_gb']} GB VRAM)" if hw["gpu"]["detected"] else "No NVIDIA GPU detected (cloud LLMs recommended)",
    )
    add(
        "ollama",
        "ok" if hw["ollama_running"] else "info",
        "Reachable on 127.0.0.1:11434" if hw["ollama_running"] else "Not running (optional — BM25 & cloud providers still work)",
    )

    secret_file = os.path.join(root, ".secret_key")
    if os.path.isfile(secret_file):
        try:
            mode = os.stat(secret_file).st_mode & 0o777
            add(
                "secret_key",
                "ok" if mode in (0o600, 0o400) or hw["os"] == "Windows" else "warn",
                f"Present (mode {oct(mode)})",
                None if mode in (0o600, 0o400) or hw["os"] == "Windows" else f"Run: chmod 600 {secret_file}",
            )
        except OSError:
            add("secret_key", "warn", "Unable to inspect permissions")
    else:
        add("secret_key", "info", "Will be auto-generated on first provider key save")

    if os.path.isfile(sqlite_path):
        try:
            conn = sqlite3.connect(sqlite_path)
            res = conn.execute("PRAGMA quick_check").fetchone()
            conn.close()
            ok = bool(res and res[0] == "ok")
            add("sqlite", "ok" if ok else "error", f"{sqlite_path} ({res[0] if res else 'unknown'})")
        except Exception as e:
            add("sqlite", "error", f"Database error: {e}")
    else:
        add("sqlite", "info", "Not created yet (initialized on first start)")

    # Check enabled modules have required imports installed
    missing_mods = [m for m in mods if m["enabled"] and not m["installed"]]
    if missing_mods:
        names = ", ".join(m["id"] for m in missing_mods)
        extras = ",".join(extras_for_modules([m["id"] for m in missing_mods]))
        add(
            "modules",
            "error",
            f"Enabled module(s) missing packages: {names}",
            f"Run: doremon modules install {missing_mods[0]['id']}  (or pip install -e '.[{extras}]')",
        )
    else:
        enabled_names = ", ".join(m["id"] for m in mods if m["enabled"])
        add("modules", "ok", f"All enabled modules ready: {enabled_names}")

    port_busy = _port_in_use("127.0.0.1", port)
    add(
        "port",
        "info" if port_busy else "ok",
        f"Port {port} is currently in use (server may already be running)" if port_busy else f"Port {port} is free",
    )

    errors = sum(1 for c in checks if c["status"] == "error")
    warnings = sum(1 for c in checks if c["status"] == "warn")
    return {
        "healthy": errors == 0,
        "errors": errors,
        "warnings": warnings,
        "hardware": hw,
        "checks": checks,
        "modules": mods,
    }
