import re

_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|yo|sup|thanks|thank you|ok|okay|bye|goodbye|good\s+(?:morning|afternoon|evening|night))\b[.!?\s]*$",
    re.IGNORECASE,
)

_EXPLICIT_SEARCH_RE = re.compile(
    r"\b(?:search\s+(?:the\s+web|online|for|google)|google\s+|look\s+up\s+(?:online|on\s+the\s+web)|find\s+online)\b",
    re.IGNORECASE,
)

_LIVE_INFO_RE = re.compile(
    r"\b(?:latest|today'?s?|yesterday'?s?|current|currently|right\s+now|breaking|"
    r"news|weather|forecast|stock\s+price|exchange\s+rate|score|standings|"
    r"release\s+date|version\s+of|who\s+is|who\s+won|when\s+is|price\s+of|"
    r"202[5-9]|203\d)\b",
    re.IGNORECASE,
)

_LOCAL_OR_CODING_RE = re.compile(
    r"\b(?:refactor|debug|fix\s+this|explain\s+(?:recursion|this\s+code|the\s+code|how\s+)|"
    r"write\s+(?:a\s+)?(?:function|script|class|code|sql|regex|test)|"
    r"my\s+(?:code|file|repo|project|resume|pdf|document))\b",
    re.IGNORECASE,
)


def is_explicit_web_search(text: str | None) -> bool:
    return bool(text and _EXPLICIT_SEARCH_RE.search(text))


def should_auto_search(text: str | None) -> bool:
    """Return True only when a query likely needs live internet information."""
    if not text:
        return False
    cleaned = text.strip()
    if len(cleaned) < 5 or _GREETING_RE.match(cleaned):
        return False
    if _EXPLICIT_SEARCH_RE.search(cleaned):
        return True
    if _LOCAL_OR_CODING_RE.search(cleaned):
        return False
    return bool(_LIVE_INFO_RE.search(cleaned))
