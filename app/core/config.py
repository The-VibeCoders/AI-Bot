import os
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOREMON_",
        env_file=os.path.join(_ROOT_DIR, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8000
    allowed_origins: str = ""
    log_level: str = "INFO"
    log_format: str = "text"
    enabled_modules: str = "all"
    auth_required: bool = False
    rate_limit_rpm: int = 60
    sandbox_mode: bool = False
    sandbox_ttl_hours: int = 24

    max_hot_memories: int = 500
    stm_window: int = 6
    embed_model: str = "nomic-embed-text"
    sd_model_id: str = "stablediffusionapi/realistic-vision-v51"
    vector_dim: int = 768
    max_tool_call_loops: int = 10
    approval_timeout: int = 120
    max_doc_context_chars: int = 24000
    max_pdf_vision_pages: int = 5
    min_pdf_text_chars: int = 50

    local_user: str = Field(default="local_user")

    @property
    def parsed_allowed_origins(self) -> list[str]:
        raw = self.allowed_origins or f"http://127.0.0.1:{self.port},http://localhost:{self.port}"
        return [o.strip() for o in raw.split(",") if o.strip()]


settings = Settings()

# Backwards-compatible module constants used across the codebase
BASE_DIR = _ROOT_DIR
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "doremon.db")
SESSIONS_DIR = os.path.join(BASE_DIR, "sessions")
PROJECTS_DIR = os.path.join(BASE_DIR, "projects")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
PDFS_DIR = os.path.join(BASE_DIR, "pdfs")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")

MAX_HOT_MEMORIES = settings.max_hot_memories
STM_WINDOW = settings.stm_window
EMBED_MODEL = settings.embed_model
SD_MODEL_ID = settings.sd_model_id
VECTOR_DIM = settings.vector_dim
MAX_TOOL_CALL_LOOPS = settings.max_tool_call_loops
APPROVAL_TIMEOUT = settings.approval_timeout
MAX_DOC_CONTEXT_CHARS = settings.max_doc_context_chars
MAX_PDF_VISION_PAGES = settings.max_pdf_vision_pages
MIN_PDF_TEXT_CHARS = settings.min_pdf_text_chars

LOCAL_USER = settings.local_user

HOST = settings.host
PORT = settings.port
ALLOWED_ORIGINS = settings.parsed_allowed_origins
ENABLED_MODULES = settings.enabled_modules
AUTH_REQUIRED = settings.auth_required
RATE_LIMIT_RPM = settings.rate_limit_rpm
SANDBOX_MODE = settings.sandbox_mode
SANDBOX_TTL_HOURS = settings.sandbox_ttl_hours
SANDBOX_DIR = os.path.join(PROJECTS_DIR, "sandbox")
