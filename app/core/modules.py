import os
from fastapi import HTTPException

ALL_MODULES: tuple[str, ...] = (
    "chat",
    "website_bot",
    "rag",
    "web",
    "images",
    "pdf_gen",
    "coding_agent",
)

# Single source of truth used by FastAPI guards, `doremon setup`, `doremon doctor`, and `doremon modules`.
MODULE_CATALOG: dict[str, dict] = {
    "chat": {
        "label": "Core Chat & ModelRouter",
        "description": "FastAPI server, obsidian web UI, 7 providers, auto-routing, SQLite history, CLI",
        "extra": None,
        "imports": ["fastapi", "uvicorn", "pydantic_settings", "httpx", "cryptography"],
        "requires_gpu": False,
        "required": True,
    },
    "website_bot": {
        "label": "Website Bot, Crawler & /portal",
        "description": "Multi-tenant API, BYOK encrypted keys, Shadow DOM widget.js, same-domain crawler",
        "extra": "crawler",
        "imports": ["bs4", "requests"],
        "requires_gpu": False,
        "required": False,
    },
    "rag": {
        "label": "RAG & PDF Reading",
        "description": "ChromaDB vector store, PyMuPDF/pypdf 4-tier extraction, BM25 hybrid retrieval",
        "extra": "rag",
        "imports": ["chromadb", "pypdf", "fitz", "numpy"],
        "requires_gpu": False,
        "required": False,
    },
    "web": {
        "label": "Live Web Search",
        "description": "DuckDuckGo search and SSRF-hardened page fetching",
        "extra": "web",
        "imports": ["ddgs", "bs4", "requests"],
        "requires_gpu": False,
        "required": False,
    },
    "pdf_gen": {
        "label": "PDF Generator",
        "description": "Markdown to styled multi-page A4 PDF documents",
        "extra": "pdf_gen",
        "imports": ["fitz"],
        "requires_gpu": False,
        "required": False,
    },
    "coding_agent": {
        "label": "Coding Agent",
        "description": "Self-verifying repo edits, search, syntax checks, Git undo/redo, approvals",
        "extra": None,
        "imports": [],
        "requires_gpu": False,
        "required": False,
    },
    "images": {
        "label": "Image Studio (GPU recommended)",
        "description": "Local Stable Diffusion txt2img/img2img + Pillow editor (large download ~2+ GB)",
        "extra": "images",
        "imports": ["torch", "diffusers", "transformers", "PIL"],
        "requires_gpu": True,
        "required": False,
    },
}

PRESETS: dict[str, tuple[str, ...]] = {
    "minimal": ("chat",),
    "website-bot": ("chat", "website_bot", "rag"),
    "developer": ("chat", "coding_agent", "web", "rag"),
    "full": ALL_MODULES,
}


def extras_for_modules(modules: list[str] | tuple[str, ...] | frozenset[str]) -> list[str]:
    extras: list[str] = []
    for mod in modules:
        info = MODULE_CATALOG.get(mod)
        extra = info.get("extra") if info else None
        if extra and extra not in extras:
            extras.append(extra)
    return extras


def parse_enabled_modules(raw: str | None = None) -> frozenset[str]:
    """Parse DOREMON_ENABLED_MODULES CSV; 'chat' is always enabled."""
    value = raw if raw is not None else os.getenv("DOREMON_ENABLED_MODULES", "")
    if not value or not value.strip() or value.strip().lower() == "all":
        return frozenset(ALL_MODULES)
    chosen = {item.strip().lower() for item in value.split(",") if item.strip()}
    chosen.add("chat")
    return frozenset(m for m in chosen if m in ALL_MODULES)


def get_enabled_modules() -> frozenset[str]:
    return parse_enabled_modules()


def is_module_enabled(module: str) -> bool:
    return module.strip().lower() in get_enabled_modules()


def require_module(module: str):
    """FastAPI dependency enforcing that a feature module is enabled in this package."""
    mod_key = module.strip().lower()

    def _guard():
        if not is_module_enabled(mod_key):
            raise HTTPException(
                status_code=403,
                detail=f"Module '{mod_key}' is disabled in this package.",
            )

    return _guard
