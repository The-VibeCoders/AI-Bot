import ast
import atexit
import json
import mimetypes
import os
import re
import uuid
import time
import threading
import ollama
from app.core.config import (
    APPROVAL_TIMEOUT,
    BASE_DIR,
    MAX_DOC_CONTEXT_CHARS,
    MAX_PDF_VISION_PAGES,
    MAX_TOOL_CALL_LOOPS,
    PROJECTS_DIR,
    SESSIONS_DIR,
    STM_WINDOW,
)
from app.core.logging_config import get_logger
from app.core.memory_manager import (
    compress_session_summary,
    extract_explicit_fact,
    should_embed_chat_turn,
)
from app.core.modules import is_module_enabled
from app.core.project_map import build_project_map, invalidate_project_map
from app.core.sandbox import get_sandbox_workspace, get_user_pdfs_dir, get_user_uploads_dir
from app.core.storage import SQLiteStore
from app.core.understanding import (
    plan_turn,
    repair_and_parse_json,
    strip_tool_call_blocks,
    validate_tool_call,
)
from app.utils.compat import embed_or_none
from app.services.scraper_service import fetch_page_text, get_web_context
from app.utils.search_intent import is_explicit_web_search, should_auto_search
from app.utils.image_intent import extract_image_prompt
from app.core.providers.manager import ProviderManager
from app.core.providers.model_router import AUTO_MODEL_ID, ModelRouter, estimate_tokens
from app.core.providers.base import ProviderError, CONTEXT_LENGTH_EXCEEDED, sanitize_error
from app.core.security import is_sandbox_mode, is_valid_session_id, resolve_within
from app.personalities.registry import PersonalityRegistry

logger = get_logger("agent")


class _NullCollection:
    def count(self):
        return 0

    def get(self, *args, **kwargs):
        return {"ids": [], "documents": [], "metadatas": []}


class _NullMemoryDB:
    """No-op vector store used when the 'rag' module is disabled."""
    collection = _NullCollection()

    def remember(self, *args, **kwargs):
        return None

    def batch_save(self, *args, **kwargs):
        return None

    def recall(self, *args, **kwargs):
        return ""

    def recall_by_session(self, *args, **kwargs):
        return ""

    def clear(self, *args, **kwargs):
        return None

    def get_recent(self, *args, **kwargs):
        return []

    def has_file_hash(self, *args, **kwargs):
        return False

    def delete_by_metadata(self, *args, **kwargs):
        return None

    @property
    def msg_count(self):
        return 0


class LocalDoremonMaster:
    def __init__(self, db_path: str | None = None):
        self.bot_name = "Doremon"
        self._db = None
        self._img_service = None
        self._init_lock = threading.Lock()
        self.store = SQLiteStore(db_path=db_path)
        self.store.migrate_from_json(SESSIONS_DIR, PROJECTS_DIR)
        self.provider_manager = ProviderManager()
        self.model_router = ModelRouter(db_path=db_path)
        self.pending_approvals = {}
        self._approval_lock = threading.Lock()
        self._model_cache = None
        self._model_cache_time = 0
        self._model_cache_ttl = 30
        self._cancel_events: dict[str, threading.Event] = {}
        self._cancel_lock = threading.Lock()

        # User state tracking: user_id -> dict
        self.users_state = {}

        os.makedirs(SESSIONS_DIR, exist_ok=True)
        PersonalityRegistry.discover()
        atexit.register(self._shutdown)

    @property
    def db(self):
        if self._db is None:
            with self._init_lock:
                if self._db is None:
                    if not is_module_enabled("rag"):
                        self._db = _NullMemoryDB()
                    else:
                        from app.core.database import ChromaMemoryDB
                        self._db = ChromaMemoryDB()
        return self._db

    @db.setter
    def db(self, value):
        self._db = value

    @property
    def img_service(self):
        if self._img_service is None:
            with self._init_lock:
                if self._img_service is None:
                    if not is_module_enabled("images"):
                        raise RuntimeError("Module 'images' is disabled in this package.")
                    from app.services.image_service import ImageService
                    self._img_service = ImageService()
        return self._img_service

    @img_service.setter
    def img_service(self, value):
        self._img_service = value

    def _init_user(self, user_id: str):
        if user_id not in self.users_state:
            new_session_id = uuid.uuid4().hex
            self.users_state[user_id] = {
                "sessions": {new_session_id: {"messages": [], "attachments": [], "summary": ""}},
                "active_session": new_session_id,
                "model": AUTO_MODEL_ID,
                "personality": "standard",
                "work_dir": "",
                "undo_point": None
            }
            self._load_user_sessions(user_id)

    def _load_user_sessions(self, user_id: str):
        store = getattr(self, "store", None)
        if store is None:
            return
        for data in store.list_sessions(user_id):
            sid = data["id"]
            self.users_state[user_id]["sessions"][sid] = {
                "messages": data.get("messages", []),
                "attachments": data.get("attachments", []),
                "summary": data.get("summary", ""),
            }

    def _get_user_state(self, user_id: str):
        self._init_user(user_id)
        return self.users_state[user_id]

    def _get_stm(self, user_id: str, session_id: str = None) -> list:
        state = self._get_user_state(user_id)
        sid = session_id or state["active_session"]
        if sid not in state["sessions"]:
            state["sessions"][sid] = {"messages": [], "attachments": []}
        return state["sessions"][sid]["messages"]

    def get_active_session(self, user_id: str) -> str:
        return self._get_user_state(user_id)["active_session"]

    def get_current_model(self, user_id: str) -> str:
        return self._get_user_state(user_id)["model"]

    def get_active_personality(self, user_id: str):
        state = self._get_user_state(user_id)
        return PersonalityRegistry.get(state.get("personality", "standard"))

    def set_personality(self, user_id: str, personality_id: str) -> str:
        state = self._get_user_state(user_id)
        personality = PersonalityRegistry.get(personality_id)
        if not personality:
            return f"[ERROR] Personality '{personality_id}' not found"
        state["personality"] = personality_id
        return f"[PERSONALITY] Switched to '{personality.name}'"

    def get_work_dir(self, user_id: str) -> str:
        if is_sandbox_mode():
            ws = get_sandbox_workspace(user_id)
            self._get_user_state(user_id)["work_dir"] = ws
            return ws
        return self._get_user_state(user_id).get("work_dir", "")

    def set_work_dir(self, user_id: str, path: str) -> str:
        state = self._get_user_state(user_id)
        if is_sandbox_mode():
            ws = get_sandbox_workspace(user_id)
            if path:
                try:
                    resolved = resolve_within(ws, path)
                    if not os.path.isdir(resolved):
                        return f"[ERROR] Directory does not exist inside your sandbox: {path}"
                    state["work_dir"] = resolved
                    return f"[SUCCESS] Sandbox workspace set to '{os.path.basename(resolved) or 'root'}'"
                except ValueError:
                    return "[ERROR] Web sandbox restricts workspace to your isolated folder."
            state["work_dir"] = ws
            return "[SUCCESS] Sandbox workspace active."
        if path and not os.path.isdir(path):
            return f"[ERROR] Directory does not exist: {path}"
        state["work_dir"] = path
        if path:
            self.record_project_use(user_id, path)
            git_dir = os.path.join(path, ".git")
            if not os.path.isdir(git_dir):
                try:
                    import subprocess
                    subprocess.run(["git", "init"], cwd=path, capture_output=True, text=True, timeout=10)
                    return f"[SUCCESS] Working directory set to '{path}'. Git repository initialized."
                except Exception:
                    pass
        return f"[SUCCESS] Working directory set to '{path or '(none)'}'"

    def _projects_path(self, user_id: str) -> str:
        path = os.path.join(PROJECTS_DIR, f"{user_id}.json")
        os.makedirs(PROJECTS_DIR, exist_ok=True)
        return path

    def _load_projects(self, user_id: str) -> list:
        path = self._projects_path(user_id)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return []

    def _save_projects(self, user_id: str, projects: list):
        path = self._projects_path(user_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(projects, f, indent=2)

    def get_recent_projects(self, user_id: str) -> list:
        store = getattr(self, "store", None)
        return store.list_projects(user_id) if store else self._load_projects(user_id)

    def record_project_use(self, user_id: str, path: str):
        now = time.time()
        name = os.path.basename(os.path.normpath(path))
        pid = uuid.uuid5(uuid.NAMESPACE_DNS, path.lower()).hex
        store = getattr(self, "store", None)
        if store:
            store.record_project(user_id, pid, name, path, now)
            return
        projects = self._load_projects(user_id)
        projects = [p for p in projects if p.get("id") != pid]
        projects.insert(0, {"id": pid, "name": name, "path": path, "timestamp": now})
        self._save_projects(user_id, projects[:10])

    def remove_recent_project(self, user_id: str, project_id: str):
        store = getattr(self, "store", None)
        if store:
            store.remove_project(user_id, project_id)
            return
        projects = self._load_projects(user_id)
        projects = [p for p in projects if p.get("id") != project_id]
        self._save_projects(user_id, projects)

    # ── Fact Memory CRUD ─────────────────────────────────────────────

    def get_facts(self, user_id: str, scope: str | None = None) -> list[dict]:
        store = getattr(self, "store", None)
        return store.list_facts(user_id, scope=scope) if store else []

    def add_fact(self, user_id: str, content: str, scope: str = "global") -> dict | None:
        store = getattr(self, "store", None)
        if not store or not content or not content.strip():
            return None
        return store.add_fact(user_id, content, scope=scope)

    def delete_fact(self, user_id: str, fact_id: str) -> bool:
        store = getattr(self, "store", None)
        return store.delete_fact(user_id, fact_id) if store else False

    def approve_tool(self, req_id: str, approved: bool) -> bool:
        with self._approval_lock:
            entry = self.pending_approvals.get(req_id)
            if not entry:
                return False
            entry["approved"] = approved
            entry["resolved"] = True
            entry.get("event", threading.Event()).set()
            return True

    def git_undo(self, user_id: str) -> str:
        state = self._get_user_state(user_id)
        work_dir = state.get("work_dir", "")
        if not work_dir or not os.path.isdir(work_dir):
            return "[ERROR] Working directory not set or does not exist"
        try:
            import subprocess
            save = subprocess.run(["git", "rev-parse", "HEAD"], cwd=work_dir, capture_output=True, text=True, timeout=10)
            if save.returncode == 0:
                state["undo_point"] = save.stdout.strip()
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=work_dir, capture_output=True, text=True, timeout=10)
            dirty_note = "\n[NOTE] Uncommitted working-tree changes were discarded." if dirty.stdout.strip() else ""
            result = subprocess.run(["git", "reset", "--hard", "HEAD~1"], cwd=work_dir, capture_output=True, text=True, timeout=10)
            output = result.stdout[:3000] if result.stdout else ""
            if result.stderr:
                output += "\n" + result.stderr[:2000] if output else result.stderr[:2000]
            if "fatal" in (result.stdout + result.stderr).lower():
                return f"[ERROR] Undo failed: {output}"
            return f"[SUCCESS] Undo successful.{dirty_note}\n{output}"
        except Exception as e:
            return f"[ERROR] git_undo: {e}"

    def git_redo(self, user_id: str) -> str:
        state = self._get_user_state(user_id)
        work_dir = state.get("work_dir", "")
        undo_point = state.get("undo_point")
        if not undo_point:
            return "[ERROR] Nothing to redo (no undo point saved)"
        if not work_dir or not os.path.isdir(work_dir):
            return "[ERROR] Working directory not set or does not exist"
        try:
            import subprocess
            result = subprocess.run(["git", "reset", "--hard", undo_point], cwd=work_dir, capture_output=True, text=True, timeout=10)
            state["undo_point"] = None
            output = result.stdout[:3000] if result.stdout else ""
            if result.stderr:
                output += "\n" + result.stderr[:2000] if output else result.stderr[:2000]
            if "fatal" in (result.stdout + result.stderr).lower():
                return f"[ERROR] Redo failed: {output}"
            return f"[SUCCESS] Redo successful.\n{output}"
        except Exception as e:
            return f"[ERROR] git_redo: {e}"

    def git_status(self, user_id: str) -> str:
        state = self._get_user_state(user_id)
        work_dir = state.get("work_dir", "")
        if not work_dir or not os.path.isdir(work_dir):
            return "[ERROR] Working directory not set or does not exist"
        try:
            import subprocess
            result = subprocess.run(["git", "status"], cwd=work_dir, capture_output=True, text=True, timeout=10)
            output = result.stdout[:3000] if result.stdout else ""
            if result.stderr:
                output += "\n" + result.stderr[:2000] if output else result.stderr[:2000]
            return output or "(no output)"
        except Exception as e:
            return f"[ERROR] git_status: {e}"

    def list_sessions(self, user_id: str) -> list[dict]:
        store = getattr(self, "store", None)
        if store:
            return store.list_sessions(user_id)
        sessions = []
        user_dir = os.path.join(SESSIONS_DIR, user_id)
        if os.path.exists(user_dir):
            for f in os.listdir(user_dir):
                if f.endswith(".json"):
                    with open(os.path.join(user_dir, f), "r", encoding="utf-8") as file:
                        sessions.append(json.load(file))
        sessions.sort(key=lambda x: x.get("timestamp", 0), reverse=True)
        return sessions

    def delete_session(self, user_id: str, session_id: str) -> bool:
        if not is_valid_session_id(session_id):
            return False
        state = self._get_user_state(user_id)
        state["sessions"].pop(session_id, None)
        if state.get("active_session") == session_id:
            if state["sessions"]:
                state["active_session"] = next(iter(state["sessions"]))
            else:
                fresh_id = uuid.uuid4().hex
                state["sessions"][fresh_id] = {"messages": [], "attachments": [], "summary": ""}
                state["active_session"] = fresh_id
        store = getattr(self, "store", None)
        if store:
            return store.delete_session(user_id, session_id)
        user_dir = os.path.join(SESSIONS_DIR, user_id)
        filepath = resolve_within(user_dir, os.path.join(user_dir, f"{session_id}.json"))
        if os.path.isfile(filepath):
            os.remove(filepath)
            return True
        return False

    def save_session(self, user_id: str, session_id: str = None, force: bool = False):
        state = self._get_user_state(user_id)
        sid = session_id or state["active_session"]
        if not is_valid_session_id(sid):
            return
        session_data = state["sessions"][sid]
        memory = session_data["messages"]
        summary = session_data.get("summary", "")
        if not memory and not summary and not force:
            return

        title = session_data.get("custom_title") or next((msg["content"][:30] + "..." for msg in memory if msg["role"] == "user"), "New Chat")
        store = getattr(self, "store", None)
        if store:
            store.save_session(
                user_id=user_id,
                session_id=sid,
                title=title,
                messages=memory,
                attachments=session_data["attachments"],
                summary=summary,
                timestamp=time.time(),
            )
            return

        user_dir = os.path.join(SESSIONS_DIR, user_id)
        os.makedirs(user_dir, exist_ok=True)
        filepath = resolve_within(user_dir, os.path.join(user_dir, f"{sid}.json"))

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({"id": sid, "title": title, "summary": summary, "messages": memory, "attachments": session_data["attachments"], "timestamp": time.time()}, f)

    def load_session(self, user_id: str, session_id: str):
        if not is_valid_session_id(session_id):
            return False
        state = self._get_user_state(user_id)
        store = getattr(self, "store", None)
        if store:
            data = store.load_session(user_id, session_id)
            if data:
                state["active_session"] = data["id"]
                state["sessions"][data["id"]] = {
                    "messages": data.get("messages", []),
                    "attachments": data.get("attachments", []),
                    "summary": data.get("summary", ""),
                    "custom_title": data.get("title") if data.get("title") and data.get("title") != "New Chat" else None,
                }
                return True
            return False
        user_dir = os.path.join(SESSIONS_DIR, user_id)
        filepath = resolve_within(user_dir, os.path.join(user_dir, f"{session_id}.json"))
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                state["active_session"] = data["id"]
                state["sessions"][data["id"]] = {
                    "messages": data.get("messages", []),
                    "attachments": data.get("attachments", []),
                    "summary": data.get("summary", ""),
                    "custom_title": data.get("title") if data.get("title") and data.get("title") != "New Chat" else None,
                }
                return True
        return False

    def add_attachment(self, user_id: str, filename: str, session_id: str = None, display_name: str = None):
        state = self._get_user_state(user_id)
        sid = session_id or state["active_session"]
        if sid not in state["sessions"]:
            state["sessions"][sid] = {"messages": [], "attachments": []}
        attachment = {"filename": filename, "displayName": display_name or filename, "timestamp": time.time()}
        state["sessions"][sid]["attachments"].append(attachment)
        self.save_session(user_id, sid)
        return attachment

    def rename_session(self, user_id: str, session_id: str, title: str) -> bool:
        if not is_valid_session_id(session_id):
            return False
        clean = (title or "").strip()[:120]
        if not clean:
            return False
        state = self._get_user_state(user_id)
        if session_id in state["sessions"]:
            state["sessions"][session_id]["custom_title"] = clean
        store = getattr(self, "store", None)
        if store:
            return store.rename_session(user_id, session_id, clean)
        return False

    def new_session(self, user_id: str, session_id: str = None):
        state = self._get_user_state(user_id)
        sid = session_id or uuid.uuid4().hex
        state["active_session"] = sid
        state["sessions"][sid] = {"messages": [], "attachments": []}

    def switch_model(self, user_id: str, model_name: str, session_id: str = None) -> str:
        state = self._get_user_state(user_id)
        state["model"] = model_name
        return f"[SWITCH] Switched to '{model_name}'"

    def invalidate_model_cache(self):
        self._model_cache = None
        self._model_cache_time = 0

    def clear_context(self, user_id: str, session_id: str = None):
        sid = session_id or self.get_active_session(user_id)
        self._get_stm(user_id, sid).clear()
        self.save_session(user_id, sid, force=True)
        return f"Context cleared for session {sid[:8]}..."

    def wipe_memory(self, user_id: str):
        self.db.clear(user_id=user_id)
        return f"All vector memory wiped for user {user_id}."

    def get_available_models(self, force_refresh: bool = False) -> list[str]:
        now = time.time()
        if not force_refresh and self._model_cache and (now - self._model_cache_time) < self._model_cache_ttl:
            return self._model_cache

        models = []
        try:
            resp = ollama.list()
            models_raw = resp.get("models", []) if isinstance(resp, dict) else resp.models
            models = [m.model if hasattr(m, "model") else m["model"] for m in models_raw]
        except Exception:
            pass
        cloud = self.provider_manager.list_cloud_models()
        for c in cloud:
            models.append(f"{c['provider']}:{c['model']}")

        self._model_cache = models
        self._model_cache_time = now
        return models

    def get_model_statuses(self, force_refresh: bool = False) -> list[dict]:
        router = getattr(self, "model_router", None)
        if router is None:
            return []
        return router.get_all_statuses(self.get_available_models(force_refresh=force_refresh))

    def _select_model_for_turn(
        self,
        requested_model: str,
        needed_tokens: int = 512,
        requires_vision: bool = False,
        requires_tools: bool = False,
        task_type: str = "chat",
        exclude: set[str] | None = None,
    ) -> tuple[str | None, dict | None]:
        router = getattr(self, "model_router", None)
        available = self.get_available_models()
        if requested_model and requested_model != AUTO_MODEL_ID:
            if not exclude or requested_model not in exclude:
                return requested_model, None
        if not available or router is None:
            return (requested_model if requested_model != AUTO_MODEL_ID else None), None
        picked = router.select_best(
            candidates=available,
            needed_tokens=needed_tokens,
            requires_vision=requires_vision,
            requires_tools=requires_tools,
            task_type=task_type,
            provider_manager=self.provider_manager,
            exclude=exclude,
        )
        if picked:
            return picked["model_id"], picked
        return None, None

    def _parse_legacy_tool_args(self, args_str: str) -> dict:
        """Parse keyword arguments supporting quotes, escapes, and nested punctuation."""
        args = {}
        i = 0
        n = len(args_str)
        while i < n:
            while i < n and args_str[i] in " ,\t\r\n":
                i += 1
            if i >= n:
                break
            key_start = i
            while i < n and (args_str[i].isalnum() or args_str[i] == "_"):
                i += 1
            key = args_str[key_start:i]
            while i < n and args_str[i] in " \t":
                i += 1
            if not key or i >= n or args_str[i] != "=":
                break
            i += 1
            while i < n and args_str[i] in " \t":
                i += 1
            if i >= n:
                break
            if args_str[i] in ('"', "'"):
                quote = args_str[i]
                i += 1
                buf = []
                while i < n:
                    ch = args_str[i]
                    if ch == "\\" and i + 1 < n:
                        nxt = args_str[i + 1]
                        escape_map = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "'": "'", "\\": "\\"}
                        buf.append(escape_map.get(nxt, "\\" + nxt))
                        i += 2
                    elif ch == quote:
                        i += 1
                        break
                    else:
                        buf.append(ch)
                        i += 1
                args[key] = "".join(buf)
            else:
                val_start = i
                while i < n and args_str[i] != ",":
                    i += 1
                raw_val = args_str[val_start:i].strip()
                try:
                    args[key] = ast.literal_eval(raw_val)
                except (ValueError, SyntaxError):
                    if raw_val.lower() == "true":
                        args[key] = True
                    elif raw_val.lower() == "false":
                        args[key] = False
                    elif raw_val.lower() in ("null", "none"):
                        args[key] = None
                    else:
                        args[key] = raw_val
        return args

    def _parse_tool_calls(self, text: str) -> list[dict]:
        """Parse fenced JSON tool_call blocks and legacy balanced [[TOOL_CALL: ...]] markers."""
        results: list[dict] = []

        # 1. Preferred format: ```tool_call\n{"name": "...", "arguments": {...}}\n```
        json_block_re = re.compile(r"```tool_call\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
        for block in json_block_re.findall(text):
            payload = repair_and_parse_json(block)
            if payload is None:
                continue
            items = payload if isinstance(payload, list) else [payload]
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("name"), str):
                    args = item.get("arguments")
                    if args is None:
                        args = item.get("args", {})
                    if not isinstance(args, dict):
                        args = {}
                    results.append({"name": item["name"].strip(), "args": args})

        # 2. Legacy balanced-paren format: [[TOOL_CALL: name(k="v")]]
        marker = "[[TOOL_CALL:"
        pos = 0
        while True:
            start = text.find(marker, pos)
            if start == -1:
                break
            cursor = start + len(marker)
            while cursor < len(text) and text[cursor] in " \t\r\n":
                cursor += 1
            name_start = cursor
            while cursor < len(text) and (text[cursor].isalnum() or text[cursor] == "_"):
                cursor += 1
            name = text[name_start:cursor]
            while cursor < len(text) and text[cursor] in " \t":
                cursor += 1
            if not name or cursor >= len(text) or text[cursor] != "(":
                pos = cursor
                continue
            cursor += 1
            args_start = cursor
            depth = 1
            in_quote = None
            while cursor < len(text) and depth > 0:
                ch = text[cursor]
                if in_quote:
                    if ch == "\\" and cursor + 1 < len(text):
                        cursor += 2
                        continue
                    if ch == in_quote:
                        in_quote = None
                else:
                    if ch in ('"', "'"):
                        in_quote = ch
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                cursor += 1
            if depth == 0:
                args_str = text[args_start:cursor - 1]
                end = text.find("]]", cursor)
                if end != -1:
                    results.append({"name": name, "args": self._parse_legacy_tool_args(args_str)})
                    pos = end + 2
                    continue
            pos = cursor

        return results

    def _execute_agent_tool(self, tool_name: str, tool_args: dict, personality, user_id: str, work_dir: str):
        """Execute a single tool call, returning (result_text, optional_extra_event)."""
        if tool_name == "git_undo":
            return self.git_undo(user_id), None
        if tool_name == "git_redo":
            return self.git_redo(user_id), None
        if tool_name == "git_status":
            return self.git_status(user_id), None
        if tool_name == "web_search":
            if not is_module_enabled("web"):
                return "[ERROR] Module 'web' is disabled in this package.", None
            query = str(tool_args.get("query", "")).strip()
            if not query:
                return "[ERROR] Search query is required.", None
            res = get_web_context(query)
            return res or "No web search results found.", None
        if tool_name == "fetch_url":
            if not is_module_enabled("web"):
                return "[ERROR] Module 'web' is disabled in this package.", None
            url = str(tool_args.get("url", "")).strip()
            return fetch_page_text(url), None
        if tool_name == "generate_image":
            if not is_module_enabled("images"):
                return "[ERROR] Module 'images' is disabled in this package.", None
            prompt = str(tool_args.get("prompt", "")).strip()
            if not prompt:
                return "[ERROR] Image prompt is required.", None
            msg, filename = self.draw(prompt)
            extra = {"type": "image", "filename": filename, "prompt": prompt} if filename else None
            return msg, extra
        if tool_name == "generate_pdf":
            if not is_module_enabled("pdf_gen"):
                return "[ERROR] Module 'pdf_gen' is disabled in this package.", None
            title = str(tool_args.get("title", "")).strip()
            content = str(tool_args.get("content", "")).strip()
            filename_arg = tool_args.get("filename")
            pdf_dir = get_user_pdfs_dir(user_id)
            msg, out_name = self.create_pdf(title, content, filename_arg, output_dir=pdf_dir)
            extra = {"type": "pdf", "filename": out_name, "title": title, "url": f"/pdfs/{out_name}"} if out_name else None
            return msg, extra
        res = personality.execute_tool(tool_name, tool_args, work_dir)
        if tool_name in ("write_file", "patch_file", "undo_file_edit") and work_dir:
            invalidate_project_map(work_dir)
        return res, None

    def _handle_tool_calls(self, response: str, state: dict, user_id: str, sid: str):
        """Post-process response for tool calls, execute them, and return follow-up context."""
        tool_calls = self._parse_tool_calls(response)
        if not tool_calls:
            return response, None

        personality = self.get_active_personality(user_id)
        work_dir = state.get("work_dir", "")
        tool_results = []

        for tc in tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]

            schemas = getattr(personality, "tools", [])
            valid, err_msg = validate_tool_call(tool_name, tool_args, schemas)
            if not valid:
                yield {"type": "tool_status", "tool": tool_name, "status": "error", "detail": err_msg}
                tool_results.append(f"Invalid tool call '{tool_name}': {err_msg}")
                continue

            if tool_name in personality.requires_approval:
                req_id = uuid.uuid4().hex
                event = threading.Event()
                with self._approval_lock:
                    self.pending_approvals[req_id] = {
                        "resolved": False,
                        "approved": None,
                        "command": tool_args.get("command", ""),
                        "tool": tool_name,
                        "event": event,
                    }
                try:
                    yield {"type": "approval", "req_id": req_id, "tool": tool_name, "args": tool_args}

                    deadline = time.monotonic() + APPROVAL_TIMEOUT
                    timed_out = False
                    cancelled = False
                    while not event.is_set():
                        if self._check_cancelled(sid):
                            cancelled = True
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            timed_out = True
                            break
                        event.wait(timeout=min(0.25, remaining))

                    with self._approval_lock:
                        entry = self.pending_approvals.get(req_id)
                        approved = bool(entry and entry["approved"])
                finally:
                    with self._approval_lock:
                        self.pending_approvals.pop(req_id, None)

                if cancelled:
                    yield {"type": "approval_result", "approved": False, "reason": "cancelled"}
                    tool_results.append(f"Tool '{tool_name}' was cancelled by the user.")
                elif timed_out:
                    yield {"type": "approval_result", "approved": False, "reason": "timeout"}
                    tool_results.append(f"Tool '{tool_name}' timed out waiting for user approval.")
                elif approved:
                    yield {"type": "tool_status", "tool": tool_name, "status": "running"}
                    result, extra_event = self._execute_agent_tool(tool_name, tool_args, personality, user_id, work_dir)
                    if extra_event:
                        yield extra_event
                    status = "error" if str(result).startswith("[ERROR]") else "done"
                    yield {"type": "tool_status", "tool": tool_name, "status": status}
                    yield {"type": "approval_result", "approved": True, "result": result[:300]}
                    tool_results.append(f"Tool '{tool_name}' executed:\n{result}")
                else:
                    yield {"type": "approval_result", "approved": False}
                    tool_results.append(f"Tool '{tool_name}' was denied by the user.")
            else:
                try:
                    yield {"type": "tool_status", "tool": tool_name, "status": "running"}
                    result, extra_event = self._execute_agent_tool(tool_name, tool_args, personality, user_id, work_dir)
                    if extra_event:
                        yield extra_event
                    status = "error" if str(result).startswith("[ERROR]") else "done"
                    yield {"type": "tool_status", "tool": tool_name, "status": status}
                    tool_results.append(f"Tool '{tool_name}' executed:\n{result}")
                except ValueError as e:
                    tool_results.append(f"Error executing '{tool_name}': {e}")

        follow_up = "\n\n".join(tool_results)
        yield follow_up

    def _get_cancel_event(self, session_id: str) -> threading.Event:
        with self._cancel_lock:
            if session_id not in self._cancel_events:
                self._cancel_events[session_id] = threading.Event()
            return self._cancel_events[session_id]

    def cancel_stream(self, session_id: str):
        with self._cancel_lock:
            event = self._cancel_events.get(session_id)
            if event:
                event.set()

    def _check_cancelled(self, session_id: str) -> bool:
        with self._cancel_lock:
            event = self._cancel_events.get(session_id)
            return event is not None and event.is_set()

    def _get_vision_capable_models(self, limit: int = 5) -> list[str]:
        candidates = []
        for entry in self.provider_manager.list_cloud_models():
            full_id = f"{entry['provider']}:{entry['model']}"
            try:
                p = self.provider_manager.get_provider(full_id)
                if getattr(p, "supports_vision", False) or getattr(p, "supports_native_pdf", False):
                    candidates.append(full_id)
            except Exception:
                continue
            if len(candidates) >= limit:
                break
        return candidates

    def _get_relevant_attachments(self, state: dict, sid: str, user_msg: str, attachments: str | None) -> list[dict]:
        session_atts = state.get("sessions", {}).get(sid, {}).get("attachments", [])
        if not session_atts:
            return []

        if attachments:
            wanted = {name.strip().lower() for name in attachments.split(",") if name.strip()}
            matched = [
                att for att in session_atts
                if str(att.get("filename", "")).lower() in wanted
                or str(att.get("displayName", "")).lower() in wanted
            ]
            if matched:
                return matched
            return session_atts[-1:]

        low = user_msg.lower()
        file_hints = (
            "this file", "that file", "the file", "this pdf", "that pdf", "the pdf",
            "pdf", "this document", "that document", "the document", "uploaded file",
            "attached file", "inside that file", "inside the file", "resume", "cv",
            "report", "paper", "contract", "invoice", "summarize", "summary",
            "overview", "what is in", "what does it say", "explain this", "read this",
            "this image", "the image", "this picture", "this photo", "screenshot",
            "this code", "the code", "this script",
        )
        if any(h in low for h in file_hints):
            return session_atts
        matched_by_name = []
        for att in session_atts:
            dname = str(att.get("displayName", "")).lower()
            stem = os.path.splitext(dname)[0]
            if dname and (dname in low or (len(stem) >= 3 and stem in low)):
                matched_by_name.append(att)
        return matched_by_name

    def _build_pdf_context(
        self,
        state: dict,
        sid: str,
        user_msg: str,
        attachments: str | None,
        provider,
        user_id: str | None = None,
    ) -> tuple[str, list[dict], list[str]]:
        """Build grounded context for PDF, text/code, and image attachments."""
        relevant_atts = self._get_relevant_attachments(state, sid, user_msg, attachments)
        if not relevant_atts:
            return "", [], []

        uploads_dir = get_user_uploads_dir(user_id) if (user_id and is_sandbox_mode()) else os.path.join(BASE_DIR, "uploads")
        per_doc_budget = max(2000, MAX_DOC_CONTEXT_CHARS // max(1, len(relevant_atts)))
        sections: list[str] = []
        media: list[dict] = []
        unreadable: list[str] = []
        text_exts = {
            ".txt", ".py", ".js", ".ts", ".html", ".css", ".json", ".md",
            ".csv", ".xml", ".yaml", ".yml", ".sh", ".bat", ".ps1",
        }
        image_exts = {".png", ".jpg", ".jpeg", ".gif", ".webp"}

        for att in relevant_atts:
            fname = str(att.get("filename", ""))
            display_name = str(att.get("displayName", fname))
            ext = os.path.splitext(fname)[1].lower()
            try:
                file_path = resolve_within(uploads_dir, os.path.join(uploads_dir, fname))
            except ValueError:
                continue
            if not os.path.isfile(file_path):
                continue

            if ext == ".pdf" or att.get("type") == "pdf":
                from app.services.pdf_service import (
                    cache_extracted_text,
                    extract_pdf_text,
                    load_cached_text,
                    render_pdf_pages,
                    select_relevant_chunks,
                )
                cached = load_cached_text(file_path)
                if cached and cached.strip():
                    snippet = select_relevant_chunks(cached, user_msg, max_chars=per_doc_budget)
                    sections.append(f"[Extracted PDF: {display_name}]\n{snippet}")
                    continue

                extracted = extract_pdf_text(file_path)
                if extracted["status"] == "ok" and extracted["text"].strip():
                    try:
                        cache_extracted_text(file_path, extracted["text"])
                    except OSError:
                        pass
                    snippet = select_relevant_chunks(extracted["text"], user_msg, max_chars=per_doc_budget)
                    sections.append(f"[Extracted PDF: {display_name}]\n{snippet}")
                    continue

                if extracted["status"] == "scanned":
                    if getattr(provider, "supports_native_pdf", False):
                        try:
                            with open(file_path, "rb") as fh:
                                media.append({
                                    "mime_type": "application/pdf",
                                    "data": fh.read(),
                                    "filename": display_name,
                                })
                            sections.append(f"[Attached Scanned PDF: {display_name} — sent directly as PDF document]")
                            continue
                        except OSError:
                            pass
                    if getattr(provider, "supports_vision", False):
                        try:
                            png_pages = render_pdf_pages(file_path, max_pages=MAX_PDF_VISION_PAGES)
                            for idx, img_bytes in enumerate(png_pages, start=1):
                                media.append({
                                    "mime_type": "image/png",
                                    "data": img_bytes,
                                    "filename": f"{display_name}_page_{idx}.png",
                                })
                            if png_pages:
                                sections.append(
                                    f"[Attached Scanned PDF: {display_name} — sent {len(png_pages)} page image(s) for visual reading]"
                                )
                                continue
                        except Exception:
                            pass
                    unreadable.append(display_name)
                elif extracted["status"] == "error":
                    unreadable.append(display_name)

            elif ext in text_exts or att.get("type") == "text":
                try:
                    from app.services.pdf_service import select_relevant_chunks
                    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
                        content = fh.read()
                    if content.strip():
                        snippet = select_relevant_chunks(content, user_msg, max_chars=per_doc_budget)
                        sections.append(f"[Attached File: {display_name}]\n{snippet}")
                except OSError:
                    unreadable.append(display_name)

            elif ext in image_exts or att.get("type") == "image":
                if getattr(provider, "supports_vision", False):
                    try:
                        mime = mimetypes.guess_type(file_path)[0] or "image/png"
                        with open(file_path, "rb") as fh:
                            media.append({
                                "mime_type": mime,
                                "data": fh.read(),
                                "filename": display_name,
                            })
                        sections.append(f"[Attached Image: {display_name} — sent for visual reading]")
                    except OSError:
                        unreadable.append(display_name)
                else:
                    unreadable.append(display_name)

        return "\n\n---\n\n".join(sections), media, unreadable

    def chat_stream(
        self,
        user_id: str,
        user_msg: str,
        session_id: str = None,
        attachments: str = None,
        user_provider_override: dict | None = None,
    ):
        user_msg = user_msg.strip()
        if not user_msg and not attachments:
            return

        raw_user_msg = user_msg
        if attachments:
            file_list = attachments.split(',')
            user_msg = f"[Attached files: {', '.join(file_list)}]\n{user_msg}"

        state = self._get_user_state(user_id)
        sid = session_id or state["active_session"]
        model = state["model"]
        stm = self._get_stm(user_id, sid)

        if not attachments and is_module_enabled("images"):
            img_prompt = extract_image_prompt(user_msg)
            if img_prompt:
                try:
                    msg, filename = self.draw(img_prompt)
                    yield json.dumps({"token": msg})
                    if filename:
                        yield json.dumps({"type": "image", "filename": filename, "prompt": img_prompt})
                    stm.extend([{"role": "user", "content": user_msg}, {"role": "assistant", "content": msg}])
                    if len(stm) > STM_WINDOW:
                        sess_entry = state["sessions"].setdefault(sid, {"messages": stm, "attachments": [], "summary": ""})
                        sess_entry["summary"] = compress_session_summary("", stm[:-STM_WINDOW])
                    self.save_session(user_id, sid)
                except Exception as e:
                    yield json.dumps({"token": f"[ERROR] {sanitize_error(str(e))}"})
                return

        personality = self.get_active_personality(user_id)
        work_dir = self.get_work_dir(user_id)
        if is_sandbox_mode():
            state["work_dir"] = work_dir

        session_atts = state.get("sessions", {}).get(sid, {}).get("attachments", [])
        has_pdf_att = bool(
            any(
                str(a.get("filename", "")).lower().endswith(".pdf") or a.get("type") == "pdf"
                for a in session_atts
            )
            or (attachments and ".pdf" in attachments.lower())
        )
        has_img_att = bool(
            any(
                os.path.splitext(str(a.get("filename", "")))[1].lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp"}
                or a.get("type") == "image"
                for a in session_atts
            )
        )
        if getattr(personality, "id", "") == "coding_agent":
            task_type = "coding"
        elif has_img_att:
            task_type = "vision"
        elif has_pdf_att:
            task_type = "pdf"
        else:
            task_type = "chat"

        est_needed = estimate_tokens(raw_user_msg or user_msg) + 512
        requires_tools = task_type == "coding"
        attempted_models: set[str] = set()
        using_byok = bool(user_provider_override and user_provider_override.get("api_key"))
        active_model = model
        routed_from_auto = (model == AUTO_MODEL_ID) and not using_byok

        if using_byok:
            try:
                provider = self.provider_manager.build_ephemeral_provider(
                    provider_type=user_provider_override.get("provider_type", "openai_compatible"),
                    model_id=user_provider_override.get("model", ""),
                    api_key=user_provider_override["api_key"],
                    base_url=user_provider_override.get("base_url"),
                )
                active_model = f"byok:{provider.model_id}"
                yield json.dumps({
                    "type": "model_status",
                    "model": active_model,
                    "reason": "personal key (session only)",
                })
            except Exception as e:
                yield json.dumps({"token": f"[ERROR] {sanitize_error(str(e))}"})
                return
        else:
            if routed_from_auto:
                picked_id, picked_info = self._select_model_for_turn(
                    AUTO_MODEL_ID,
                    needed_tokens=est_needed,
                    requires_tools=requires_tools,
                    task_type=task_type,
                )
                if not picked_id:
                    yield json.dumps({"token": "[ERROR] No available models found. Add a cloud provider or start Ollama."})
                    return
                active_model = picked_id
                yield json.dumps({
                    "type": "model_status",
                    "model": active_model,
                    "reason": f"auto ({task_type}, {picked_info['status']['remaining_tokens']} tokens left)" if picked_info else f"auto ({task_type})",
                })

            try:
                provider = self.provider_manager.get_provider(active_model)
            except Exception as e:
                yield json.dumps({"token": f"[ERROR] {sanitize_error(str(e))}"})
                return

        # Unified deterministic TurnPlan (intent, entities, context budgets)
        turn_plan = plan_turn(
            raw_user_msg or user_msg,
            has_attachments=bool(attachments),
            has_session_docs=bool(session_atts),
            personality_id=getattr(personality, "id", "standard"),
            total_budget=MAX_DOC_CONTEXT_CHARS,
        )

        # Tier 1-4 attachment context resolution (PDFs, text/code, images)
        doc_context, media_items, unreadable_pdfs = self._build_pdf_context(
            state, sid, raw_user_msg or user_msg, attachments, provider, user_id=user_id
        )

        if unreadable_pdfs and not doc_context and not media_items:
            names = ", ".join(unreadable_pdfs)
            vision_models = self._get_vision_capable_models()
            suggestion = (
                f"\n\nConfigured vision/PDF-capable models you can switch to: {', '.join(vision_models)}"
                if vision_models
                else "\n\nAdd a vision/PDF-capable provider (Gemini, Claude, or OpenAI) under **Providers** to read scanned PDFs."
            )
            notice = (
                f"I cannot visually read **{names}** with the active model (`{model}`) because it is "
                "image-based or a scanned PDF (no selectable text layer) and this model does not support visual/PDF input."
                f"{suggestion}"
            )
            yield json.dumps({"token": notice})
            stm.extend([{"role": "user", "content": user_msg}, {"role": "assistant", "content": notice}])
            if len(stm) > STM_WINDOW:
                sess_entry = state["sessions"].setdefault(sid, {"messages": stm, "attachments": [], "summary": ""})
                sess_entry["summary"] = compress_session_summary("", stm[:-STM_WINDOW])
            self.save_session(user_id, sid)
            return

        # Build context using TurnPlan budgets (never pollutes ChromaDB when embeddings are offline)
        user_vec = embed_or_none(user_msg) if is_module_enabled("rag") else None
        context_parts: list[str] = []

        # Pinned user facts + rolling session summary
        facts = self.get_facts(user_id)
        if facts:
            facts_block = "\n".join(f"- {f['content']}" for f in facts[:20])
            context_parts.append(f"[Pinned User Facts]\n{facts_block}")

        sess_entry = state.get("sessions", {}).get(sid, {})
        ctx_limit = max(1, int(sess_entry.get("context_window") or STM_WINDOW))
        prompt_history = stm[-ctx_limit:] if ctx_limit > 0 else []
        older_history = stm[:-ctx_limit] if len(stm) > ctx_limit else []
        session_summary = compress_session_summary("", older_history) if older_history else sess_entry.get("summary", "")
        if session_summary:
            context_parts.append(f"[Earlier Conversation Summary]\n{session_summary}")

        if getattr(personality, "id", "") == "coding_agent" and work_dir and os.path.isdir(work_dir):
            proj_map = build_project_map(work_dir)
            if proj_map:
                context_parts.append(proj_map)

        if doc_context:
            context_parts.append(
                "IMPORTANT: The document content below was ALREADY extracted or attached from the user's file(s). "
                "Answer directly using this content; do NOT say you cannot read or access uploaded files.\n\n"
                f"{doc_context}"
            )

        recall_limit = 20 if turn_plan.is_summary else 3
        past_recall = self.db.recall(user_id=user_id, query_vector=user_vec, limit=recall_limit) if (user_vec and is_module_enabled("rag")) else ""
        if past_recall and past_recall != "No past memory available yet.":
            mem_budget = turn_plan.budgets.get("memory", MAX_DOC_CONTEXT_CHARS)
            context_parts.append(past_recall[:mem_budget])

        if not doc_context and not media_items and turn_plan.refers_to_files and is_module_enabled("rag"):
            session_docs = self.db.recall_by_session(user_id, sid, limit=15, role="system_document")
            if session_docs:
                context_parts.append(f"[Most Recent Documents]:\n{session_docs}")

        should_search = is_module_enabled("web") and (
            turn_plan.explicit_web_search
            or (not doc_context and not media_items and turn_plan.needs_web_search)
        )
        if should_search:
            web_data = get_web_context(raw_user_msg or user_msg)
            if web_data:
                web_budget = turn_plan.budgets.get("web", 6000) or 6000
                context_parts.append(f"Web:\n{web_data[:web_budget]}")
                if user_vec:
                    self.db.remember(role="system_document", content=f"Learned from Web:\n{web_data}", user_id=user_id, session_id=sid)

        past_context = "\n\n".join(context_parts)

        # Build personality-aware system prompt
        sys_template = personality.system_prompt
        sys_prompt = sys_template.replace("{context}", past_context).replace("{work_dir}", work_dir or "(not set)")
        active_context = [{"role": "system", "content": sys_prompt}] + prompt_history + [{"role": "user", "content": user_msg}]

        router = getattr(self, "model_router", None)
        prompt_token_est = sum(estimate_tokens(m.get("content", "")) for m in active_context)
        requires_vision = bool(media_items)
        max_failovers = 3

        try:
            full_response = ""
            tool_loop_count = 0
            was_cancelled = False
            seen_call_counts: dict[str, int] = {}

            while True:
                if tool_loop_count >= MAX_TOOL_CALL_LOOPS:
                    yield json.dumps({"token": "\n\n[SYSTEM] Max tool call depth reached. Stopping tool execution loop."})
                    break
                tool_loop_count += 1

                ans_chunks = []
                call_media = media_items if tool_loop_count == 1 and media_items else None
                emitted_visible = False
                failover_attempts = 0

                while True:
                    stream_kwargs = {"messages": active_context, "stream": True, "media": call_media}
                    if getattr(provider, "supports_native_tools", False):
                        call_tools = getattr(personality, "tools", None) or None
                        if call_tools:
                            stream_kwargs["tools"] = call_tools
                    t0 = time.monotonic()
                    try:
                        stream = provider.chat_stream(**stream_kwargs)
                        for chunk in stream:
                            if self._check_cancelled(sid):
                                was_cancelled = True
                                yield json.dumps({"token": "\n\n[Response cancelled by user]"})
                                break
                            ans_chunks.append(chunk)
                            # Do not leak synthetic native tool_call JSON blocks as visible user tokens
                            if not chunk.lstrip().startswith("```tool_call"):
                                emitted_visible = True
                                yield json.dumps({"token": chunk})
                        latency_ms = (time.monotonic() - t0) * 1000.0
                        if router is not None and not was_cancelled and not using_byok:
                            hdrs = getattr(provider, "last_rate_limit_headers", None)
                            if hdrs:
                                router.record_rate_limit_headers(active_model, hdrs)
                            comp_est = estimate_tokens("".join(ans_chunks))
                            router.record_success(
                                active_model,
                                prompt_tokens=prompt_token_est,
                                completion_tokens=comp_est,
                                latency_ms=latency_ms,
                            )
                        break
                    except ProviderError as err:
                        if err.code == CONTEXT_LENGTH_EXCEEDED:
                            raise
                        if using_byok:
                            raise
                        if router is not None:
                            router.record_failure(active_model, err.code, str(err))
                        attempted_models.add(active_model)

                        # Fail over only before emitting any visible token
                        if emitted_visible or failover_attempts >= max_failovers:
                            raise
                        fallback_id, fallback_info = self._select_model_for_turn(
                            AUTO_MODEL_ID,
                            needed_tokens=prompt_token_est + 256,
                            requires_vision=requires_vision,
                            requires_tools=requires_tools,
                            task_type=task_type,
                            exclude=attempted_models,
                        )
                        if not fallback_id:
                            raise
                        prev_model = active_model
                        active_model = fallback_id
                        provider = self.provider_manager.get_provider(active_model)
                        ans_chunks = []
                        failover_attempts += 1
                        yield json.dumps({
                            "type": "model_status",
                            "model": active_model,
                            "reason": f"failover from {prev_model} ({err.code})",
                            "remaining_tokens": fallback_info["status"]["remaining_tokens"] if fallback_info else None,
                        })

                response_text = "".join(ans_chunks).strip()
                visible_text = strip_tool_call_blocks(response_text)
                if visible_text:
                    full_response = f"{full_response}\n{visible_text}".strip() if full_response else visible_text

                # Detect repeated identical tool calls before re-executing
                parsed_calls = self._parse_tool_calls(response_text)
                if not parsed_calls:
                    break

                call_sig = json.dumps(parsed_calls, sort_keys=True)
                seen_call_counts[call_sig] = seen_call_counts.get(call_sig, 0) + 1
                if seen_call_counts[call_sig] >= 3:
                    yield json.dumps({
                        "token": "\n\n[SYSTEM] Stopped repeated identical tool call loop. Try rephrasing or switching models."
                    })
                    break

                if seen_call_counts[call_sig] == 2:
                    active_context.append({"role": "assistant", "content": response_text})
                    active_context.append({
                        "role": "user",
                        "content": (
                            "[SYSTEM NOTICE] You already executed that EXACT tool call with the same arguments "
                            "and already received the result above. Do NOT call it again. "
                            "Proceed immediately to the next step (e.g. call write_file/patch_file) "
                            "or provide your final answer to the user."
                        ),
                    })
                    continue

                # Check for tool calls
                gen = self._handle_tool_calls(response_text, state, user_id, sid)
                follow_up_text = None
                for event in gen:
                    if isinstance(event, dict):
                        yield json.dumps(event)
                        if event.get("type") == "approval_result" and follow_up_text is None:
                            if event.get("approved"):
                                follow_up_text = "Tool executed successfully."
                            else:
                                follow_up_text = "Tool execution was denied."
                    else:
                        follow_up_text = event

                if follow_up_text is None:
                    break

                # Feed tool results back as a user message so ALL providers (incl. Groq/Llama)
                # reliably consume the result instead of ignoring mid-conversation system roles.
                active_context.append({"role": "assistant", "content": response_text})
                active_context.append({
                    "role": "user",
                    "content": (
                        "[TOOL RESULT — already executed; do NOT repeat identical calls]\n"
                        f"{follow_up_text}\n\n"
                        "Continue with the user's task using this result (for example, create the requested "
                        "files with write_file, or summarize the outcome for the user)."
                    ),
                })
                # Loop continues for follow-up

            # Save session (skip if cancelled) — strip raw tool_call blocks & maintain rolling summary
            if not was_cancelled:
                clean_reply = strip_tool_call_blocks(full_response) or full_response
                explicit_fact = extract_explicit_fact(raw_user_msg)
                if explicit_fact:
                    self.add_fact(user_id, explicit_fact)

                stm.extend([{"role": "user", "content": user_msg}, {"role": "assistant", "content": clean_reply}])
                sess_entry = state["sessions"].setdefault(sid, {"messages": stm, "attachments": [], "summary": ""})
                if len(stm) > STM_WINDOW:
                    sess_entry["summary"] = compress_session_summary("", stm[:-STM_WINDOW])
                self.save_session(user_id, sid)
                if should_embed_chat_turn(raw_user_msg):
                    self.db.remember("user", user_msg, user_id=user_id, session_id=sid, precomputed_vector=user_vec)
                if should_embed_chat_turn(clean_reply):
                    self.db.remember("assistant", clean_reply, user_id=user_id, session_id=sid)

        except ProviderError as e:
            if e.code == CONTEXT_LENGTH_EXCEEDED and len(stm) > 2:
                yield json.dumps({"token": "\n\n[SYSTEM] Context too long. Reducing prompt window for the next retry without deleting saved chat history..."})
                sess_entry = state["sessions"].setdefault(sid, {"messages": stm, "attachments": [], "summary": ""})
                sess_entry["context_window"] = 2
                sess_entry["summary"] = compress_session_summary("", stm[:-2])
                self.save_session(user_id, sid)
                yield json.dumps({"token": "\n[SYSTEM] Please resend your message. Older messages remain saved in this chat."})
            else:
                yield json.dumps({"token": f"\n{sanitize_error(str(e))}"})
        except Exception as e:
            yield json.dumps({"token": f"[ERROR] {sanitize_error(str(e))}"})
        finally:
            with self._cancel_lock:
                self._cancel_events.pop(sid, None)

    def read_legal_pdf(self, path: str, user_id: str, session_id: str):
        from app.services.pdf_service import ingest_pdf
        return ingest_pdf(path, self.db, user_id, session_id)

    def read_legal_pdf_detailed(self, path: str, user_id: str, session_id: str) -> dict:
        from app.services.pdf_service import ingest_pdf_detailed
        return ingest_pdf_detailed(path, self.db, user_id, session_id)

    def draw(self, prompt: str, seed=None):
        return self.img_service.draw(prompt, seed)

    def create_pdf(self, title: str, content: str, filename: str | None = None, output_dir: str | None = None):
        from app.services.pdf_gen_service import generate_pdf
        return generate_pdf(title, content, filename=filename, output_dir=output_dir)

    def _shutdown(self):
        if self._img_service is not None:
            self._img_service.unload()
        store = getattr(self, "store", None)
        if store is not None:
            store.close()
        router = getattr(self, "model_router", None)
        if router is not None:
            router.close()