import math
import re
from collections import Counter

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "about", "by", "from",
    "and", "or", "but", "if", "do", "does", "did", "can", "could", "would",
    "should", "will", "you", "your", "me", "my", "we", "our", "i", "it",
    "this", "that", "these", "those", "have", "has", "had", "what", "how",
    "when", "where", "who", "which", "any", "some", "please", "hi", "hello",
})


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]{2,}", (text or "").lower())
    return [w for w in words if w not in _STOPWORDS]


def retrieve_knowledge(
    query: str,
    items: list[dict],
    intent: str = "inquiry",
    top_k: int = 4,
    min_score: float = 0.2,
) -> tuple[str, list[dict]]:
    """
    Read-only, bot-scoped BM25 retrieval over approved FAQs/docs (client, job, inquiry).
    Returns (formatted_context_block, matched_items).
    """
    approved = [it for it in (items or []) if it.get("approved", True)]
    if not approved:
        return "", []

    q_tokens = _tokenize(query)
    if not q_tokens:
        return "", []

    docs_tokens: list[list[str]] = []
    for it in approved:
        title = str(it.get("title", ""))
        content = str(it.get("content", ""))
        cat = str(it.get("category", "inquiry"))
        # Mild title boost by repeating title tokens twice
        docs_tokens.append(_tokenize(f"{title} {title} {cat} {content}"))

    n_docs = len(docs_tokens)
    avg_dl = sum(len(d) for d in docs_tokens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for d in docs_tokens:
        for tok in set(d):
            df[tok] += 1

    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, dict]] = []
    for idx, d in enumerate(docs_tokens):
        if not d:
            continue
        tf = Counter(d)
        dl = len(d)
        score = 0.0
        for qt in set(q_tokens):
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / max(1.0, avg_dl))
            score += idf * (freq * (k1 + 1.0)) / max(1e-9, denom)
        # Small boost when item category matches classified intent
        if score > 0 and approved[idx].get("category") == intent:
            score *= 1.15
        if score >= min_score:
            scored.append((score, approved[idx]))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    matched = [it for _, it in scored[:top_k]]
    if not matched:
        return "", []

    blocks = []
    for it in matched:
        cat = str(it.get("category", "inquiry")).upper()
        title = str(it.get("title", "")).strip()
        content = str(it.get("content", "")).strip()[:2000]
        blocks.append(f"[{cat}] {title}\n{content}")
    return "\n\n---\n\n".join(blocks), matched
