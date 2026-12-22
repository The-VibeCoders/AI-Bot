import hashlib
import math
import re
from collections import Counter

_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where",
    "which", "who", "whom", "whose", "how", "why", "are", "was", "were", "have",
    "has", "had", "does", "did", "can", "could", "would", "should", "about",
    "into", "your", "file", "pdf", "document", "page", "please", "tell", "give",
    "show", "find", "attached", "inside", "there", "their", "they", "been",
}

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric/underscore tokenizer keeping exact IDs, codes, and identifiers."""
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) >= 2 and t not in _STOP_WORDS]


def compute_file_hash(file_path: str) -> str:
    """Compute SHA-256 hex digest of a file for deduplication."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bm25_scores(docs: list[str], query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Pure-Python BM25 scoring over a list of text chunks."""
    if not docs:
        return []
    q_tokens = tokenize(query)
    if not q_tokens:
        return [0.0] * len(docs)

    tokenized_docs = [tokenize(d) for d in docs]
    doc_lens = [len(td) for td in tokenized_docs]
    avgdl = (sum(doc_lens) / len(docs)) if docs else 1.0
    if avgdl == 0:
        return [0.0] * len(docs)

    n_docs = len(docs)
    df: Counter[str] = Counter()
    tf_list: list[Counter[str]] = []
    for td in tokenized_docs:
        tf = Counter(td)
        tf_list.append(tf)
        for term in set(q_tokens):
            if tf[term] > 0:
                df[term] += 1

    scores = []
    for idx, tf in enumerate(tf_list):
        dl = doc_lens[idx]
        denom_base = k1 * (1.0 - b + b * (dl / avgdl))
        s = 0.0
        for term in q_tokens:
            freq = tf[term]
            if freq == 0:
                continue
            doc_freq = df[term]
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            s += idf * ((freq * (k1 + 1.0)) / (freq + denom_base))
        scores.append(s)
    return scores


def rrf_fuse(ranked_lists: list[list[int]], k: int = 60) -> list[int]:
    """Fuse multiple ranked index lists using Reciprocal Rank Fusion."""
    fused: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, doc_idx in enumerate(ranking, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + (1.0 / (k + rank))
    return [idx for idx, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]


def rank_chunks_hybrid(
    chunks: list[str],
    query: str,
    vector_ranked_indices: list[int] | None = None,
) -> list[int]:
    """Return chunk indices ordered by hybrid BM25 + optional vector rank via RRF."""
    if not chunks:
        return []

    scores = bm25_scores(chunks, query)
    bm25_order = [
        idx for idx, score in sorted(enumerate(scores), key=lambda kv: (-kv[1], kv[0]))
        if score > 0
    ]

    ranked_lists = []
    if bm25_order:
        ranked_lists.append(bm25_order)
    if vector_ranked_indices:
        valid_vec = [i for i in vector_ranked_indices if 0 <= i < len(chunks)]
        if valid_vec:
            ranked_lists.append(valid_vec)

    if not ranked_lists:
        return list(range(len(chunks)))
    if len(ranked_lists) == 1:
        return ranked_lists[0]
    return rrf_fuse(ranked_lists)
