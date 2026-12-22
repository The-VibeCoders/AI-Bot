import ollama
from app.core.config import EMBED_MODEL


def embed_or_none(text: str) -> list[float] | None:
    """Return an embedding vector from Ollama, or None if embeddings are unavailable."""
    if not text or not text.strip():
        return None
    try:
        result = ollama.embed(model=EMBED_MODEL, input=text)
        embeddings = result.get("embeddings", []) if isinstance(result, dict) else getattr(result, "embeddings", [])
        if embeddings and len(embeddings) > 0:
            vec = list(embeddings[0])
            if vec and any(v != 0.0 for v in vec):
                return vec
        # Fallback for older Ollama API versions
        legacy = ollama.embeddings(model=EMBED_MODEL, prompt=text)
        vec = legacy.get("embedding", []) if isinstance(legacy, dict) else getattr(legacy, "embedding", [])
        if vec and any(v != 0.0 for v in vec):
            return list(vec)
    except Exception:
        return None
    return None


def _embed(text: str) -> list[float] | None:
    """Backwards-compatible alias that returns None instead of polluting ChromaDB with zero vectors."""
    return embed_or_none(text)


def _extract_chunk_token(chunk) -> str:
    """Extract token from stream chunk supporting dict or object formats."""
    try:
        if hasattr(chunk, "message"):
            return chunk.message.content or ""
        return (chunk.get("message") or {}).get("content", "")
    except Exception:
        return ""
