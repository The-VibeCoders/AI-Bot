import ast
import json
import re
from dataclasses import dataclass, field

from app.core.config import MAX_DOC_CONTEXT_CHARS
from app.utils.image_intent import extract_image_prompt
from app.utils.search_intent import is_explicit_web_search, should_auto_search

_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
_SUMMARY_RE = re.compile(
    r"\b(?:what is in|summary|summarize|overview|everything|list all|tldr|tl;dr)\b",
    re.IGNORECASE,
)
_FILE_HINT_RE = re.compile(
    r"\b(?:this file|that file|the file|this pdf|that pdf|the pdf|pdf|"
    r"this document|that document|the document|uploaded file|attached file|"
    r"inside that file|inside the file|resume|cv|report|paper|contract|invoice|"
    r"summarize|summary|overview|what is in|what does it say|explain this|read this|"
    r"this image|the image|this picture|this photo|screenshot|this code|the code|this script)\b",
    re.IGNORECASE,
)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_JSON_BLOCK_STRIP_RE = re.compile(r"```tool_call\s*.*?\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class TurnPlan:
    primary_intent: str
    intents: list[str] = field(default_factory=list)
    image_prompt: str | None = None
    urls: list[str] = field(default_factory=list)
    explicit_web_search: bool = False
    needs_web_search: bool = False
    refers_to_files: bool = False
    is_summary: bool = False
    budgets: dict[str, int] = field(default_factory=dict)


def plan_turn(
    user_msg: str,
    *,
    has_attachments: bool = False,
    has_session_docs: bool = False,
    personality_id: str = "standard",
    total_budget: int = MAX_DOC_CONTEXT_CHARS,
) -> TurnPlan:
    """Deterministically analyze user intent, entities, and context budgets before calling an LLM."""
    text = (user_msg or "").strip()
    urls = _URL_RE.findall(text)[:3]
    is_summary = bool(_SUMMARY_RE.search(text))
    explicit_search = is_explicit_web_search(text)
    image_prompt = None if has_attachments else extract_image_prompt(text)
    refers_to_files = has_attachments or (has_session_docs and bool(_FILE_HINT_RE.search(text)))

    intents: list[str] = []
    if image_prompt:
        intents.append("image_gen")
    if personality_id == "coding_agent":
        intents.append("code_agent")
    if refers_to_files:
        intents.append("doc_qa")
    if urls:
        intents.append("url_read")
    if explicit_search or (not refers_to_files and should_auto_search(text)):
        intents.append("web_research")
    if not intents:
        intents.append("chat")

    primary = intents[0]
    needs_web = explicit_search or (not refers_to_files and not is_summary and should_auto_search(text))

    # Deterministic budget allocation summing near total_budget
    if refers_to_files and needs_web:
        budgets = {
            "docs": int(total_budget * 0.65),
            "web": int(total_budget * 0.20),
            "memory": int(total_budget * 0.15),
        }
    elif refers_to_files:
        budgets = {
            "docs": int(total_budget * 0.85),
            "web": 0,
            "memory": int(total_budget * 0.15),
        }
    elif needs_web:
        budgets = {
            "docs": 0,
            "web": int(total_budget * 0.65),
            "memory": int(total_budget * 0.35),
        }
    else:
        budgets = {
            "docs": 0,
            "web": 0,
            "memory": total_budget,
        }

    return TurnPlan(
        primary_intent=primary,
        intents=intents,
        image_prompt=image_prompt,
        urls=urls,
        explicit_web_search=explicit_search,
        needs_web_search=needs_web,
        refers_to_files=refers_to_files,
        is_summary=is_summary,
        budgets=budgets,
    )


def repair_and_parse_json(raw: str):
    """Parse JSON tool call payloads, repairing common small-model formatting slips."""
    if not raw or not raw.strip():
        return None
    candidate = raw.strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Repair 1: trailing commas + JSON literals inside escaped/raw text
    fixed = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    fixed = re.sub(r"\bTrue\b", "true", fixed)
    fixed = re.sub(r"\bFalse\b", "false", fixed)
    fixed = re.sub(r"\bNone\b", "null", fixed)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # Repair 2: Python-style dict/list literal (single quotes, etc.)
    try:
        obj = ast.literal_eval(candidate)
        if isinstance(obj, (dict, list)):
            return obj
    except (ValueError, SyntaxError):
        pass

    return None


_JSON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


def validate_tool_call(tool_name: str, args: dict, tool_schemas: list[dict]) -> tuple[bool, str | None]:
    """Validate tool name, required parameters, and basic JSON schema types."""
    schema_map = {}
    for entry in tool_schemas or []:
        fn = entry.get("function", {})
        if fn.get("name"):
            schema_map[fn["name"]] = fn.get("parameters", {})

    if schema_map and tool_name not in schema_map:
        available = ", ".join(sorted(schema_map))
        return False, f"Unknown tool '{tool_name}'. Available tools: {available}"

    params = schema_map.get(tool_name, {})
    if not isinstance(args, dict):
        return False, f"Arguments for '{tool_name}' must be a JSON object."

    required = params.get("required", [])
    missing = [k for k in required if k not in args or args[k] is None]
    if missing:
        return False, f"Missing required argument(s) for '{tool_name}': {', '.join(missing)}"

    props = params.get("properties", {})
    for key, val in args.items():
        if val is None or key not in props:
            continue
        expected_type = props[key].get("type")
        py_type = _JSON_TYPES.get(expected_type)
        if py_type:
            # bool is a subclass of int in Python; guard integer/number check
            if expected_type in ("integer", "number") and isinstance(val, bool):
                return False, f"Argument '{key}' for '{tool_name}' must be {expected_type}, got boolean."
            if not isinstance(val, py_type):
                return False, f"Argument '{key}' for '{tool_name}' must be {expected_type}, got {type(val).__name__}."

    return True, None


def strip_tool_call_blocks(text: str) -> str:
    """Remove raw tool-call blocks from assistant text before saving to conversation history."""
    if not text:
        return ""
    cleaned = _JSON_BLOCK_STRIP_RE.sub("", text)
    # Remove balanced legacy [[TOOL_CALL: ...]] markers
    marker = "[[TOOL_CALL:"
    out = []
    pos = 0
    while True:
        start = cleaned.find(marker, pos)
        if start == -1:
            out.append(cleaned[pos:])
            break
        out.append(cleaned[pos:start])
        end = cleaned.find("]]", start + len(marker))
        if end == -1:
            out.append(cleaned[start:])
            break
        pos = end + 2
    return re.sub(r"\n{3,}", "\n\n", "".join(out)).strip()
