import ast
import difflib
import fnmatch
import html
import json
import os
import subprocess
from collections import defaultdict
from .base import BasePersonality
from app.core.security import resolve_within

_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache"}
_MAX_SNAPSHOTS = 20


def _verify_syntax(filepath: str, content: str) -> str:
    """Run fast local syntax validation based on file extension."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".py":
        try:
            ast.parse(content, filename=os.path.basename(filepath))
            return "Syntax check: OK (Python)"
        except SyntaxError as e:
            return f"Syntax check: ERROR (line {e.lineno}, col {e.offset}): {e.msg}"
    if ext == ".json":
        try:
            json.loads(content)
            return "Syntax check: OK (JSON)"
        except json.JSONDecodeError as e:
            return f"Syntax check: ERROR (line {e.lineno}, col {e.colno}): {e.msg}"
    if ext in (".yaml", ".yml"):
        try:
            import yaml
            yaml.safe_load(content)
            return "Syntax check: OK (YAML)"
        except ImportError:
            return ""
        except Exception as e:
            return f"Syntax check: ERROR (YAML): {e}"
    return ""


def _fuzzy_match_hint(content: str, needle: str) -> str:
    """Return closest matching lines with line numbers when patch_file cannot match verbatim."""
    file_lines = content.splitlines()
    needle_lines = needle.splitlines()
    if not file_lines or not needle_lines:
        return ""

    win = len(needle_lines)
    best_ratio = 0.0
    best_start = 0

    if win <= len(file_lines):
        needle_norm = "\n".join(line.strip() for line in needle_lines)
        for i in range(0, len(file_lines) - win + 1):
            window_norm = "\n".join(line.strip() for line in file_lines[i:i + win])
            ratio = difflib.SequenceMatcher(None, needle_norm, window_norm).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_start = i

    if best_ratio < 0.35:
        return ""

    end = min(len(file_lines), best_start + win)
    snippet = "\n".join(f"  {idx}: {file_lines[idx - 1]}" for idx in range(best_start + 1, end + 1))
    return f"\nClosest match (lines {best_start + 1}-{end}, similarity {best_ratio:.0%}):\n{snippet}"


class CodingAgentPersonality(BasePersonality):
    def __init__(self):
        # Per-work_dir LIFO snapshots: [{"filepath": str, "existed": bool, "content": str | None}]
        self._edit_snapshots: dict[str, list[dict]] = defaultdict(list)

    @property
    def id(self) -> str:
        return "coding_agent"

    @property
    def name(self) -> str:
        return "Coding Agent"

    @property
    def description(self) -> str:
        return "Autonomous coding assistant with self-verifying edits, search, shell commands, and git"

    @property
    def icon(self) -> str:
        return "⌨️"

    @property
    def system_prompt(self) -> str:
        return (
            "You are Doremon in Coding Agent mode. You are an autonomous software engineering assistant "
            "running on the user's machine. You can search, read, write, and patch files, roll back file edits, "
            "and execute shell commands. Every write_file and patch_file is automatically syntax-checked and snapshotted.\n\n"
            "When calling a tool, prefer a fenced JSON block (safe for multiline code and quotes):\n"
            "```tool_call\n"
            '{"name": "tool_name", "arguments": {"arg1": "value1"}}\n'
            "```\n"
            '(Legacy format `[[TOOL_CALL: tool_name(arg1="value1")]]` is also supported.)\n\n'
            "Available tools:\n"
            '- list_directory(path="..."): List files and folders in a directory\n'
            '- find_files(pattern="*", path="."): Recursively find files matching a glob pattern\n'
            '- grep_search(query="...", path="."): Search text across files inside the workspace\n'
            '- read_file(filepath="...", start_line=null, end_line=null): Read a file (optionally a line range)\n'
            '- write_file(filepath="...", content="..."): Write content to a file (auto syntax-checked + snapshot)\n'
            '- patch_file(filepath="...", find="...", replace="..."): Replace exact text (fuzzy hint on mismatch + syntax check)\n'
            '- undo_file_edit(filepath=null): Roll back the most recent AI file edit using its snapshot\n'
            '- execute_shell(command="..."): Run a shell command (requires user approval)\n'
            '- git_status(): Show current git status\n'
            '- git_diff(staged=false): Show git diff (working tree or staged)\n'
            '- git_commit(message="..."): Stage all changes and commit\n'
            '- git_undo(): Undo last commit (git reset --hard HEAD~1; requires user approval)\n'
            '- git_redo(): Redo a previously undone commit\n'
            '- get_working_directory(): Show the current working directory\n\n'
            "Rules:\n"
            "1. You can ONLY read or modify files inside the working directory.\n"
            "2. For execute_shell and git_undo, explain what will happen before calling the tool.\n"
            "3. Prefer find_files/grep_search and line-range read_file before making edits.\n"
            "4. If a tool reports a Syntax check ERROR or closest match hint, fix it immediately.\n"
            "5. Use git_status or git_diff to check repository state before committing.\n\n"
            "Current working directory: {work_dir}\n"
            "=== LIVE CONTEXT ===\n{context}\n==================="
        )

    @property
    def tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_directory",
                    "description": "List files and directories in a given path",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string", "description": "Directory path to list"}},
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_files",
                    "description": "Recursively find files matching a glob pattern inside the working directory",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "Glob pattern like *.py"},
                            "path": {"type": "string", "description": "Start directory (default '.')"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "grep_search",
                    "description": "Case-insensitive substring search across text files in the working directory",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Text to search for"},
                            "path": {"type": "string", "description": "Start directory (default '.')"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read the contents of a file, optionally specifying 1-based start_line and end_line",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filepath": {"type": "string", "description": "Path to the file"},
                            "start_line": {"type": "integer", "description": "Optional 1-based start line"},
                            "end_line": {"type": "integer", "description": "Optional 1-based inclusive end line"},
                        },
                        "required": ["filepath"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write content to a file (creates new file or overwrites existing)",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filepath": {"type": "string", "description": "Path to the file"},
                            "content": {"type": "string", "description": "Full file content to write"},
                        },
                        "required": ["filepath", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "patch_file",
                    "description": "Find and replace exact text in an existing file. Use for surgical edits.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filepath": {"type": "string", "description": "Path to the file"},
                            "find": {"type": "string", "description": "Exact text to find"},
                            "replace": {"type": "string", "description": "Replacement text"},
                        },
                        "required": ["filepath", "find", "replace"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "undo_file_edit",
                    "description": "Restore the previous snapshot of the most recent AI edit (or for a specific filepath)",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filepath": {"type": "string", "description": "Optional specific file to roll back"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "execute_shell",
                    "description": "Execute a shell command inside the working directory. Requires user approval.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string", "description": "Shell command to execute"}},
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_status",
                    "description": "Show the working tree status (modified, staged, untracked files)",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_diff",
                    "description": "Show git diff for unstaged or staged changes",
                    "parameters": {
                        "type": "object",
                        "properties": {"staged": {"type": "boolean", "description": "Show staged diff if true"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_commit",
                    "description": "Stage all changes and commit with a descriptive message",
                    "parameters": {
                        "type": "object",
                        "properties": {"message": {"type": "string", "description": "Commit message"}},
                        "required": ["message"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_undo",
                    "description": "Undo the last commit (git reset --hard HEAD~1). Requires user approval.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_redo",
                    "description": "Redo a previously undone commit (restore from saved undo point).",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_working_directory",
                    "description": "Show the currently set working directory",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

    @property
    def requires_approval(self) -> list[str]:
        return ["execute_shell", "git_undo"]

    def _resolve_path(self, raw_path: str, work_dir: str) -> str:
        if not work_dir or not os.path.isdir(work_dir):
            raise ValueError("Working directory is not set or does not exist.")
        if not raw_path:
            raise ValueError("Path is required.")
        candidate = raw_path if os.path.isabs(raw_path) else os.path.join(work_dir, raw_path)
        return resolve_within(work_dir, candidate)

    def _save_snapshot(self, work_dir: str, filepath: str):
        key = os.path.realpath(work_dir)
        if os.path.isfile(filepath):
            try:
                with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                    snap = {"filepath": filepath, "existed": True, "content": f.read()}
            except OSError:
                return
        else:
            snap = {"filepath": filepath, "existed": False, "content": None}
        stack = self._edit_snapshots[key]
        stack.append(snap)
        if len(stack) > _MAX_SNAPSHOTS:
            del stack[:-_MAX_SNAPSHOTS]

    def _undo_file_edit(self, work_dir: str, target_filepath: str | None = None) -> str:
        key = os.path.realpath(work_dir)
        stack = self._edit_snapshots.get(key, [])
        if not stack:
            return "[ERROR] No saved edit snapshots to undo."

        snap_idx = len(stack) - 1
        if target_filepath:
            resolved = self._resolve_path(target_filepath, work_dir)
            snap_idx = -1
            for i in range(len(stack) - 1, -1, -1):
                if stack[i]["filepath"] == resolved:
                    snap_idx = i
                    break
            if snap_idx == -1:
                return f"[ERROR] No snapshot found for {os.path.basename(resolved)}."

        snap = stack.pop(snap_idx)
        fp = snap["filepath"]
        try:
            if snap["existed"]:
                os.makedirs(os.path.dirname(os.path.abspath(fp)), exist_ok=True)
                with open(fp, "w", encoding="utf-8") as f:
                    f.write(snap["content"] or "")
                return f"[SUCCESS] Restored previous contents of {os.path.basename(fp)}."
            else:
                if os.path.isfile(fp):
                    os.remove(fp)
                return f"[SUCCESS] Removed newly created file {os.path.basename(fp)}."
        except OSError as e:
            return f"[ERROR] undo_file_edit: {e}"

    def execute_tool(self, tool_name: str, arguments: dict, work_dir: str = "") -> str:
        try:
            if tool_name == "list_directory":
                path = self._resolve_path(arguments.get("path", "."), work_dir)
                return self._list_directory(path)
            elif tool_name == "find_files":
                path = self._resolve_path(arguments.get("path", "."), work_dir)
                return self._find_files(path, work_dir, arguments.get("pattern", "*"))
            elif tool_name == "grep_search":
                path = self._resolve_path(arguments.get("path", "."), work_dir)
                return self._grep_search(path, work_dir, arguments.get("query", ""))
            elif tool_name == "read_file":
                filepath = self._resolve_path(arguments.get("filepath", ""), work_dir)
                return self._read_file(
                    filepath,
                    start_line=arguments.get("start_line"),
                    end_line=arguments.get("end_line"),
                )
            elif tool_name == "write_file":
                filepath = self._resolve_path(arguments.get("filepath", ""), work_dir)
                content = arguments.get("content", "")
                return self._write_file(filepath, content, work_dir)
            elif tool_name == "patch_file":
                filepath = self._resolve_path(arguments.get("filepath", ""), work_dir)
                find = arguments.get("find", "")
                replace = arguments.get("replace", "")
                return self._patch_file(filepath, find, replace, work_dir)
            elif tool_name == "undo_file_edit":
                if not work_dir or not os.path.isdir(work_dir):
                    raise ValueError("Working directory is not set or does not exist.")
                return self._undo_file_edit(work_dir, arguments.get("filepath"))
            elif tool_name == "execute_shell":
                return self._execute_shell(arguments.get("command", ""), work_dir)
            elif tool_name == "git_status":
                return self._git_command(["status"], work_dir)
            elif tool_name == "git_diff":
                args = ["diff", "--staged"] if _as_bool(arguments.get("staged")) else ["diff"]
                return self._git_command(args, work_dir)
            elif tool_name == "git_commit":
                msg = arguments.get("message", "Auto-commit")
                self._git_command(["add", "."], work_dir)
                return self._git_command(["commit", "-m", msg], work_dir)
            elif tool_name == "git_undo":
                return "Use the agent-level git_undo to track undo history."
            elif tool_name == "git_redo":
                return "Use the agent-level git_redo to restore from undo point."
            elif tool_name == "get_working_directory":
                return f"Current working directory: {work_dir or 'Not set'}"
            else:
                raise ValueError(f"Unknown tool: {tool_name}")
        except ValueError as e:
            if str(e).startswith("Unknown tool:"):
                raise
            return f"[ERROR] Access denied: {e}"

    def get_sidebar_ui(self, user_state: dict) -> str:
        work_dir = html.escape(str(user_state.get("work_dir", "")), quote=True)
        return f"""
<div class="personality-section">
  <div class="section-label">Working Directory</div>
  <div class="work-dir-input">
    <input type="text" id="work-dir-input" value="{work_dir}" placeholder="C:\\Path\\To\\Project" style="width:100%;padding:8px;border-radius:6px;background:#1e1e1e;color:#fff;border:1px solid #333;font-size:12px;box-sizing:border-box;" />
    <button id="set-work-dir-btn" class="tool-btn" style="justify-content:center;margin-top:6px;padding:6px;">Set Directory</button>
    <div id="work-dir-status" style="font-size:11px;color:#888;margin-top:4px;"></div>
  </div>
  <div style="display:flex;gap:6px;margin-top:8px;">
    <button id="git-undo-btn" class="tool-btn" style="flex:1;justify-content:center;padding:6px;font-size:12px;" title="Undo last commit">↩ Undo</button>
    <button id="git-redo-btn" class="tool-btn" style="flex:1;justify-content:center;padding:6px;font-size:12px;" title="Redo undone commit">↪ Redo</button>
  </div>
</div>"""

    def _list_directory(self, path: str) -> str:
        try:
            if not os.path.exists(path):
                return f"[ERROR] Path does not exist: {path}"
            items = os.listdir(path)
            result = []
            for item in sorted(items):
                full = os.path.join(path, item)
                if os.path.isdir(full):
                    result.append(f"📁 {item}/")
                elif os.path.isfile(full):
                    size = os.path.getsize(full)
                    result.append(f"📄 {item} ({size} bytes)")
                else:
                    result.append(f"❓ {item}")
            return "\n".join(result) if result else "(empty directory)"
        except Exception as e:
            return f"[ERROR] list_directory: {e}"

    def _find_files(self, start_path: str, work_dir: str, pattern: str = "*", max_results: int = 100) -> str:
        try:
            if not os.path.isdir(start_path):
                return f"[ERROR] Directory does not exist: {start_path}"
            matches = []
            base_real = os.path.realpath(work_dir)
            pat = pattern or "*"
            for root, dirs, files in os.walk(start_path):
                dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
                for fname in sorted(files):
                    if fnmatch.fnmatch(fname, pat) or fnmatch.fnmatch(fname.lower(), pat.lower()):
                        rel = os.path.relpath(os.path.join(root, fname), base_real)
                        matches.append(rel)
                        if len(matches) >= max_results:
                            matches.append(f"... (truncated at {max_results} matches)")
                            return "\n".join(matches)
            return "\n".join(matches) if matches else f"(no files matched '{pat}')"
        except Exception as e:
            return f"[ERROR] find_files: {e}"

    def _grep_search(self, start_path: str, work_dir: str, query: str, max_results: int = 50) -> str:
        try:
            if not query:
                return "[ERROR] Search query is required."
            if not os.path.exists(start_path):
                return f"[ERROR] Path does not exist: {start_path}"
            base_real = os.path.realpath(work_dir)
            q_low = query.lower()
            hits = []

            def _scan_file(fpath: str):
                try:
                    if os.path.getsize(fpath) > 2 * 1024 * 1024:
                        return
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        for lineno, line in enumerate(f, start=1):
                            if q_low in line.lower():
                                rel = os.path.relpath(fpath, base_real)
                                hits.append(f"{rel}:{lineno}: {line.strip()[:200]}")
                                if len(hits) >= max_results:
                                    return
                except OSError:
                    return

            if os.path.isfile(start_path):
                _scan_file(start_path)
            else:
                for root, dirs, files in os.walk(start_path):
                    dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
                    for fname in sorted(files):
                        _scan_file(os.path.join(root, fname))
                        if len(hits) >= max_results:
                            break
                    if len(hits) >= max_results:
                        break

            if not hits:
                return f"(no matches for '{query}')"
            if len(hits) >= max_results:
                hits.append(f"... (truncated at {max_results} matches)")
            return "\n".join(hits)
        except Exception as e:
            return f"[ERROR] grep_search: {e}"

    def _read_file(self, filepath: str, start_line=None, end_line=None) -> str:
        try:
            if not os.path.exists(filepath):
                return f"[ERROR] File not found: {filepath}"
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                if start_line is not None or end_line is not None:
                    lines = f.readlines()
                    s = max(1, int(start_line)) if start_line is not None else 1
                    e = min(len(lines), int(end_line)) if end_line is not None else len(lines)
                    sliced = lines[s - 1:e]
                    content = "".join(f"{idx}: {line}" for idx, line in enumerate(sliced, start=s))
                else:
                    content = f.read()
            if len(content) > 100000:
                content = content[:100000] + "\n\n[TRUNCATED: file too large, showing first 100000 chars]"
            return content
        except Exception as e:
            return f"[ERROR] read_file: {e}"

    def _write_file(self, filepath: str, content: str, work_dir: str = "") -> str:
        try:
            if work_dir:
                self._save_snapshot(work_dir, filepath)
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            check = _verify_syntax(filepath, content)
            suffix = f"\n{check}" if check else ""
            return f"[SUCCESS] Written {len(content)} bytes to {os.path.basename(filepath)}{suffix}"
        except Exception as e:
            return f"[ERROR] write_file: {e}"

    def _patch_file(self, filepath: str, find: str, replace: str, work_dir: str = "") -> str:
        try:
            if not os.path.exists(filepath):
                return f"[ERROR] File not found: {filepath}"
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            if find not in content:
                hint = _fuzzy_match_hint(content, find)
                return (
                    f"[ERROR] Could not find the specified text in {os.path.basename(filepath)}. "
                    f"The text must match exactly.{hint}"
                )
            if work_dir:
                self._save_snapshot(work_dir, filepath)
            count = content.count(find)
            new_content = content.replace(find, replace, 1)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(new_content)
            check = _verify_syntax(filepath, new_content)
            suffix = f"\n{check}" if check else ""
            return f"[SUCCESS] Replaced 1 occurrence in {os.path.basename(filepath)} ({count} total matches found){suffix}"
        except Exception as e:
            return f"[ERROR] patch_file: {e}"

    def _execute_shell(self, command: str, work_dir: str = "") -> str:
        try:
            if not work_dir or not os.path.isdir(work_dir):
                return "[ERROR] Working directory not set or does not exist"
            if not command or not command.strip():
                return "[ERROR] Shell command cannot be empty"

            from app.core.sandbox import build_safe_sandbox_env, check_sandbox_command, is_path_in_sandbox
            from app.core.security import is_sandbox_mode

            in_sandbox = is_sandbox_mode() or is_path_in_sandbox(work_dir)
            timeout_sec = 10 if in_sandbox else 60
            run_env = None
            if in_sandbox:
                blocked = check_sandbox_command(command)
                if blocked:
                    return f"[ERROR] {blocked}"
                run_env = build_safe_sandbox_env(work_dir)

            result = subprocess.run(
                command,
                shell=True,
                cwd=work_dir,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=run_env,
            )
            output = ""
            if result.stdout:
                output += f"stdout:\n{result.stdout[:8000 if in_sandbox else 5000]}"
            if result.stderr:
                if output:
                    output += "\n"
                output += f"stderr:\n{result.stderr[:8000 if in_sandbox else 5000]}"
            if result.returncode != 0:
                output += f"\n[Exit code: {result.returncode}]"
            return output or "(no output)"
        except subprocess.TimeoutExpired:
            return f"[ERROR] Command timed out after {timeout_sec} seconds"
        except Exception as e:
            return f"[ERROR] execute_shell: {e}"

    def _git_command(self, args: list[str], work_dir: str) -> str:
        try:
            if not work_dir or not os.path.isdir(work_dir):
                return "[ERROR] Working directory not set or does not exist"
            result = subprocess.run(
                ["git"] + args,
                cwd=work_dir,
                capture_output=True,
                text=True,
                timeout=30,
            )
            output = ""
            if result.stdout:
                output += result.stdout[:5000]
            if result.stderr:
                if output:
                    output += "\n"
                output += result.stderr[:2000]
            if result.returncode != 0 and not output:
                output = f"git returned exit code {result.returncode}"
            return output or "(no output)"
        except FileNotFoundError:
            return "[ERROR] Git is not installed or not in PATH"
        except Exception as e:
            return f"[ERROR] git: {e}"


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)
