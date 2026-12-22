import re

_NON_IMAGE_LEAD_RE = re.compile(
    r"^\s*(?:how\b|why\b|what\b|when\b|where\b|explain\b|tell me\b|show me how\b|"
    r"write\s+(?:code|a\s+script|a\s+function|python|js|html|css)\b|"
    r"fix\b|debug\b|refactor\b)",
    re.IGNORECASE,
)

_IMAGE_NOUN = (
    r"(?:image|img|picture|pic|photo|photograph|illustration|artwork|"
    r"drawing|painting|portrait|wallpaper|poster|icon|logo|sketch|rendering)"
)

_VERB = r"(?:create|generate|make|draw|paint|render|produce|design)"

_PREFIX = (
    r"^\s*(?:(?:hey|hi|hello|yo|ok|okay|doremon)[,\s]+)?"
    r"(?:(?:please|can you|could you|would you|will you)\s+)?"
    r"(?:(?:i\s+(?:want|would like|need|wanna)\s+(?:you\s+)?to|i'?d\s+like\s+(?:you\s+)?to|let'?s)\s+)?"
)

_SLASH_DRAW_RE = re.compile(r"^\s*/draw\s+(.+)$", re.IGNORECASE | re.DOTALL)

_GENERIC_NOUNS = {"image", "img", "picture", "pic", "photo", "photograph", "artwork", "rendering"}

# Matches explicit image-creation commands even after casual lead-ins or small typos
# (e.g. "hi i wan t you to make image of a persian cat"), while rejecting code/how-to phrases.
_EXPLICIT_IMAGE_RE = re.compile(
    r"\b"
    + _VERB
    + r"(?:\s+(?:me|us))?\s+"
    + r"((?:(?:a|an|some|the)\s+)?"
    + _IMAGE_NOUN
    + r")\s+(?:of|showing|depicting|with|featuring|for|about)\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)

_NON_IMAGE_CONTEXT_RE = re.compile(
    r"\b(?:how\s+to|tutorial|guide|example\s+of|code\s+to|script\s+to|function\s+(?:to|that)|method\s+to|way\s+to)\b",
    re.IGNORECASE,
)

_DIRECT_DRAW_RE = re.compile(
    _PREFIX + r"(?:draw|paint|sketch)(?:\s+(?:me|us))?\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)

_CODE_OBJECT_RE = re.compile(
    r"\b(?:code|script|function|class|svg\s+code|html|canvas|css|diagram\s+code|api|bug|error|endpoint|upload)\b",
    re.IGNORECASE,
)


def extract_image_prompt(text: str | None) -> str | None:
    """Return the cleaned image prompt if text asks to generate an image, else None."""
    if not text:
        return None
    cleaned = text.strip()
    if len(cleaned) < 4:
        return None

    m = _SLASH_DRAW_RE.match(cleaned)
    if m:
        prompt = m.group(1).strip().rstrip(".!")
        return prompt if len(prompt) >= 2 else None

    if _NON_IMAGE_LEAD_RE.match(cleaned):
        return None

    # Questions about concepts or code shouldn't trigger image generation
    if cleaned.endswith("?") and not re.match(r"^\s*(?:can|could|would|will)\s+you\b", cleaned, re.IGNORECASE):
        return None

    m = _EXPLICIT_IMAGE_RE.search(cleaned)
    if m:
        before = cleaned[:m.start()]
        if _NON_IMAGE_CONTEXT_RE.search(before):
            return None
        noun_phrase = m.group(1).strip()
        noun_word = noun_phrase.split()[-1].lower()
        subject = m.group(2).strip().rstrip(".!?")
        if _CODE_OBJECT_RE.search(subject):
            return None
        if len(subject) < 2:
            return None
        if noun_word in _GENERIC_NOUNS:
            return subject
        return f"{noun_phrase} of {subject}"

    m = _DIRECT_DRAW_RE.match(cleaned)
    if m:
        prompt = m.group(1).strip().rstrip(".!?")
        if _CODE_OBJECT_RE.search(prompt):
            return None
        return prompt if len(prompt) >= 2 else None

    return None
