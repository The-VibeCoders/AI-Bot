import os
import re
from pypdf import PdfReader

from app.core.config import MAX_DOC_CONTEXT_CHARS, MAX_PDF_VISION_PAGES, MIN_PDF_TEXT_CHARS
from app.core.database import ChromaMemoryDB
from app.services.hybrid_search import compute_file_hash, rank_chunks_hybrid

_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where",
    "which", "who", "whom", "whose", "how", "why", "are", "was", "were", "have",
    "has", "had", "does", "did", "can", "could", "would", "should", "about",
    "into", "your", "file", "pdf", "document", "page", "please", "tell", "give",
    "show", "find", "attached", "inside",
}


def _chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Splits text into overlapping chunks for retrieval."""
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += step
    return chunks


def _cache_path(pdf_path: str) -> str:
    return f"{pdf_path}.txt"


def cache_extracted_text(pdf_path: str, text: str) -> str:
    path = _cache_path(pdf_path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def load_cached_text(pdf_path: str) -> str | None:
    path = _cache_path(pdf_path)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _extract_with_pymupdf(file_path: str) -> list[str]:
    import pymupdf
    pages = []
    doc = pymupdf.open(file_path)
    try:
        for page in doc:
            pages.append(page.get_text("text") or "")
    finally:
        doc.close()
    return pages


def _extract_with_pypdf(file_path: str) -> list[str]:
    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return pages


def extract_pdf_text(file_path: str) -> dict:
    """Extract text using pymupdf with pypdf fallback, detecting scanned PDFs."""
    file_path = file_path.strip().strip('"').strip("'")
    if not os.path.exists(file_path) or not file_path.lower().endswith(".pdf"):
        return {
            "text": "",
            "pages": [],
            "page_count": 0,
            "char_count": 0,
            "status": "error",
            "error": f"File not found or invalid format: '{file_path}'",
            "extractor": None,
        }

    pages = None
    extractor = None
    last_error = None

    for name, fn in (("pymupdf", _extract_with_pymupdf), ("pypdf", _extract_with_pypdf)):
        try:
            pages = fn(file_path)
            extractor = name
            break
        except Exception as e:
            last_error = str(e)

    if pages is None:
        return {
            "text": "",
            "pages": [],
            "page_count": 0,
            "char_count": 0,
            "status": "error",
            "error": last_error or "Unknown PDF parsing error",
            "extractor": None,
        }

    formatted_parts = []
    total_chars = 0
    for idx, page_text in enumerate(pages, start=1):
        stripped = page_text.strip()
        total_chars += len(stripped)
        if stripped:
            formatted_parts.append(f"--- Page {idx} ---\n{stripped}")

    full_text = "\n\n".join(formatted_parts)
    status = "ok" if total_chars >= MIN_PDF_TEXT_CHARS else "scanned"
    return {
        "text": full_text,
        "pages": pages,
        "page_count": len(pages),
        "char_count": total_chars,
        "status": status,
        "error": None,
        "extractor": extractor,
    }


def render_pdf_pages(file_path: str, max_pages: int = MAX_PDF_VISION_PAGES, dpi: int = 150) -> list[bytes]:
    """Render up to max_pages of a PDF to PNG bytes for vision-capable models."""
    import pymupdf
    images: list[bytes] = []
    doc = pymupdf.open(file_path)
    try:
        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)
        for i in range(min(len(doc), max_pages)):
            pix = doc[i].get_pixmap(matrix=matrix)
            images.append(pix.tobytes("png"))
    finally:
        doc.close()
    return images


def select_relevant_chunks(
    text: str,
    query: str = "",
    max_chars: int = MAX_DOC_CONTEXT_CHARS,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> str:
    """Return full text if within budget, else highest-scoring overlapping chunks."""
    if not text:
        return ""
    if len(text) <= max_chars:
        return text

    chunks = _chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    is_summary = any(
        p in (query or "").lower()
        for p in ("summary", "summarize", "overview", "everything", "what is in", "list all")
    )

    if is_summary or not (query or "").strip():
        chosen_indices = []
        used = 0
        for idx, chunk in enumerate(chunks):
            if used + len(chunk) + 8 > max_chars:
                break
            chosen_indices.append(idx)
            used += len(chunk) + 8
        if not chosen_indices:
            return text[:max_chars] + "\n\n[TRUNCATED]"
        selected = "\n\n...\n\n".join(chunks[i] for i in chosen_indices)
        if len(chosen_indices) < len(chunks):
            selected += f"\n\n[Showing first {len(chosen_indices)} of {len(chunks)} sections due to context limit]"
        return selected

    ranked = rank_chunks_hybrid(chunks, query)
    chosen = []
    used = 0
    for idx in ranked:
        chunk = chunks[idx]
        if used + len(chunk) + 8 > max_chars:
            continue
        chosen.append((idx, chunk))
        used += len(chunk) + 8
        if used >= max_chars:
            break

    if not chosen:
        return text[:max_chars] + "\n\n[TRUNCATED]"

    chosen.sort(key=lambda item: item[0])
    return "\n\n...\n\n".join(chunk for _, chunk in chosen)


def ingest_pdf_detailed(file_path: str, db: ChromaMemoryDB, user_id: str, session_id: str) -> dict:
    """Extract, cache, deduplicate by SHA-256, and optionally vectorize a PDF."""
    file_path = file_path.strip().strip('"').strip("'")
    extracted = extract_pdf_text(file_path)

    if extracted["status"] == "error":
        return {
            **extracted,
            "vectorized_chunks": 0,
            "cache_path": None,
            "file_hash": None,
            "deduplicated": False,
            "message": f"[ERROR] PDF Parsing Error: {extracted['error']}",
        }

    if extracted["status"] == "scanned":
        return {
            **extracted,
            "vectorized_chunks": 0,
            "cache_path": None,
            "file_hash": None,
            "deduplicated": False,
            "message": (
                f"[WARN] '{os.path.basename(file_path)}' ({extracted['page_count']} page(s)) "
                "appears to be scanned or image-only (no selectable text found). "
                "Vision-capable models (Gemini, Claude, OpenAI) can still read it directly."
            ),
        }

    file_hash = compute_file_hash(file_path)
    cache_path = cache_extracted_text(file_path, extracted["text"])
    base_name = os.path.basename(file_path)

    if hasattr(db, "has_file_hash") and db.has_file_hash(user_id, file_hash):
        return {
            **extracted,
            "vectorized_chunks": 0,
            "cache_path": cache_path,
            "file_hash": file_hash,
            "deduplicated": True,
            "message": (
                f"📄 '{base_name}' already indexed (identical content detected) — "
                "skipped duplicate vectorization and refreshed local cache."
            ),
        }

    new_records, skipped = [], 0
    for i, page_text in enumerate(extracted["pages"]):
        if len(page_text.strip()) <= 10:
            skipped += 1
            continue
        for chunk_idx, chunk in enumerate(_chunk_text(page_text)):
            content = f"Source: {base_name}, Page {i + 1}, Chunk {chunk_idx + 1}\n{chunk}"
            record = db.remember(
                role="system_document",
                content=content,
                user_id=user_id,
                session_id=session_id,
                batch=True,
                extra_metadata={
                    "source": base_name,
                    "page": i + 1,
                    "chunk_index": chunk_idx + 1,
                    "file_hash": file_hash,
                },
            )
            if record:
                new_records.append(record)
            else:
                skipped += 1

    if new_records:
        if hasattr(db, "delete_by_metadata"):
            db.delete_by_metadata({"$and": [{"user_id": user_id}, {"session_id": session_id}, {"source": base_name}]})
        db.batch_save(new_records, user_id=user_id, session_id=session_id)
        message = (
            f"📄 Success! {len(new_records)} chunks from {extracted['page_count']} pages "
            f"extracted & vectorized into LTM. ({skipped} skipped)"
        )
    else:
        message = (
            f"📄 Extracted text from {extracted['page_count']} pages ({extracted['char_count']} chars) "
            "and cached locally for direct reading (embeddings unavailable)."
        )

    return {
        **extracted,
        "vectorized_chunks": len(new_records),
        "cache_path": cache_path,
        "file_hash": file_hash,
        "deduplicated": False,
        "message": message,
    }


def ingest_pdf(file_path: str, db: ChromaMemoryDB, user_id: str, session_id: str) -> str:
    return ingest_pdf_detailed(file_path, db, user_id, session_id)["message"]
