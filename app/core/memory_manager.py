import re

_NOISY_TURN_RE = re.compile(
    r"^\s*(?:hi|hello|hey|yo|ok|okay|k|thanks|thank you|thx|yes|no|yep|nope|sure|cool|nice|great|bye|go|done|continue)\b[.!?\s]*$",
    re.IGNORECASE,
)

_FACT_PATTERNS = (
    re.compile(r"^\s*(?:please\s+)?remember\s+(?:that\s+)?(.+)$", re.IGNORECASE),
    re.compile(r"^\s*(?:keep in mind|note that|from now on)\s*[,:]?\s*(.+)$", re.IGNORECASE),
    re.compile(r"^\s*(my\s+name\s+is\s+.+)$", re.IGNORECASE),
    re.compile(r"^\s*(i\s+prefer\s+.+)$", re.IGNORECASE),
    re.compile(r"^\s*(always\s+use\s+.+)$", re.IGNORECASE),
)


def should_embed_chat_turn(text: str | None) -> bool:
    """Filter out tiny greetings/acknowledgements so vector memory stays high-signal."""
    if not text:
        return False
    cleaned = text.strip()
    if len(cleaned) < 12:
        return False
    if _NOISY_TURN_RE.match(cleaned):
        return False
    return True


def extract_explicit_fact(user_msg: str | None) -> str | None:
    """Extract an explicit user preference or fact when prompted with cues like 'remember that...'."""
    if not user_msg:
        return None
    cleaned = user_msg.strip()
    for pat in _FACT_PATTERNS:
        m = pat.match(cleaned)
        if m:
            fact = m.group(1).strip().rstrip(".")
            if len(fact) >= 4:
                return fact[:400]
    return None


def _condense_line(role: str, content: str, limit: int = 180) -> str:
    flat = re.sub(r"\s+", " ", (content or "")).strip()
    if len(flat) > limit:
        flat = flat[:limit - 3].rstrip() + "..."
    label = "User" if role == "user" else "Assistant"
    return f"- {label}: {flat}"


def compress_session_summary(
    existing_summary: str,
    dropped_messages: list[dict],
    max_chars: int = 2000,
) -> str:
    """Fold trimmed conversation turns into a compact rolling session summary."""
    lines = []
    if existing_summary and existing_summary.strip():
        lines.extend(line.strip() for line in existing_summary.splitlines() if line.strip())

    for msg in dropped_messages:
        content = msg.get("content", "")
        if not content or len(content.strip()) < 4:
            continue
        lines.append(_condense_line(msg.get("role", "user"), content))

    summary = "\n".join(lines)
    if len(summary) > max_chars:
        # Keep the most recent summary bullets within budget
        kept = []
        used = 0
        for line in reversed(lines):
            if used + len(line) + 1 > max_chars:
                break
            kept.append(line)
            used += len(line) + 1
        kept.reverse()
        summary = "\n".join(kept)
    return summary
