import os

# Root directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SESSIONS_DIR = os.path.join(BASE_DIR, "sessions")
PROJECTS_DIR = os.path.join(BASE_DIR, "projects")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
PDFS_DIR = os.path.join(BASE_DIR, "pdfs")

MAX_HOT_MEMORIES = 500
STM_WINDOW = 6
EMBED_MODEL = "nomic-embed-text"
SD_MODEL_ID = "stablediffusionapi/realistic-vision-v51"
VECTOR_DIM = 768
MAX_TOOL_CALL_LOOPS = 10
APPROVAL_TIMEOUT = int(os.getenv("DOREMON_APPROVAL_TIMEOUT", "120"))
MAX_DOC_CONTEXT_CHARS = int(os.getenv("DOREMON_MAX_DOC_CONTEXT_CHARS", "24000"))
MAX_PDF_VISION_PAGES = int(os.getenv("DOREMON_MAX_PDF_VISION_PAGES", "5"))
MIN_PDF_TEXT_CHARS = int(os.getenv("DOREMON_MIN_PDF_TEXT_CHARS", "50"))

LOCAL_USER = "local_user"

HOST = os.getenv("DOREMON_HOST", "127.0.0.1")
PORT = int(os.getenv("DOREMON_PORT", "8000"))
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "DOREMON_ALLOWED_ORIGINS",
        f"http://127.0.0.1:{PORT},http://localhost:{PORT}",
    ).split(",")
    if origin.strip()
]