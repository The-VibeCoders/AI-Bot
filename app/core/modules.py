import os
from fastapi import HTTPException

ALL_MODULES: tuple[str, ...] = ("chat", "rag", "web", "images", "pdf_gen", "coding_agent")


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
