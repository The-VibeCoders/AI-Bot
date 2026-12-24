import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.getenv("WEBSITE_BOT_DATA_DIR") or os.path.join(BASE_DIR, "data")
DB_PATH = os.getenv("WEBSITE_BOT_DB_PATH") or os.path.join(DATA_DIR, "website_bot.db")

HOST = os.getenv("WEBSITE_BOT_HOST", "0.0.0.0" if os.getenv("PORT") else "127.0.0.1")
PORT = int(os.getenv("WEBSITE_BOT_PORT") or os.getenv("PORT") or "8100")

# Strict fail-closed defaults
AUTH_REQUIRED = os.getenv("WEBSITE_BOT_AUTH_REQUIRED", "true").strip().lower() in ("1", "true", "yes", "on")
COOKIE_SECURE = os.getenv("WEBSITE_BOT_COOKIE_SECURE", "false").strip().lower() in ("1", "true", "yes", "on")
IP_HASH_SALT = os.getenv("WEBSITE_BOT_IP_SALT") or "website-bot-local-salt-change-in-prod"
ADMIN_API_KEY = (os.getenv("WEBSITE_BOT_ADMIN_API_KEY") or "").strip()
ADMIN_SESSION_HOURS = int(os.getenv("WEBSITE_BOT_SESSION_HOURS", "24"))

# LLM settings (tool-free OpenAI-compatible endpoint)
LLM_BASE_URL = (os.getenv("WEBSITE_BOT_LLM_BASE_URL") or "https://api.groq.com/openai/v1").strip().rstrip("/")
LLM_API_KEY = (
    os.getenv("WEBSITE_BOT_LLM_API_KEY")
    or os.getenv("GROQ_API_KEY")
    or os.getenv("OPENAI_API_KEY")
    or ""
).strip()
LLM_MODEL = (os.getenv("WEBSITE_BOT_LLM_MODEL") or "llama-3.1-8b-instant").strip()
LLM_TIMEOUT_SEC = float(os.getenv("WEBSITE_BOT_LLM_TIMEOUT", "20.0"))
ALLOW_PRIVATE_LLM_URL = os.getenv("WEBSITE_BOT_ALLOW_PRIVATE_LLM_URL", "false").strip().lower() in ("1", "true", "yes", "on")

# Limits & safety caps
MAX_INPUT_CHARS = int(os.getenv("WEBSITE_BOT_MAX_INPUT_CHARS", "1500"))
MAX_OUTPUT_TOKENS = int(os.getenv("WEBSITE_BOT_MAX_OUTPUT_TOKENS", "400"))
MAX_HISTORY_TURNS = int(os.getenv("WEBSITE_BOT_MAX_HISTORY_TURNS", "6"))
RATE_LIMIT_IP_RPM = int(os.getenv("WEBSITE_BOT_IP_RPM", "12"))
RATE_LIMIT_SESSION_RPM = int(os.getenv("WEBSITE_BOT_SESSION_RPM", "8"))
RATE_LIMIT_BOT_RPM = int(os.getenv("WEBSITE_BOT_BOT_RPM", "60"))
DEFAULT_DAILY_MSG_LIMIT = int(os.getenv("WEBSITE_BOT_DAILY_MSG_LIMIT", "500"))
DEFAULT_RETENTION_DAYS = int(os.getenv("WEBSITE_BOT_RETENTION_DAYS", "30"))
MIN_KNOWLEDGE_SCORE = float(os.getenv("WEBSITE_BOT_MIN_KNOWLEDGE_SCORE", "0.2"))

DEFAULT_REFUSAL_MESSAGE = (
    "I can only help with questions about our services, career opportunities, or general inquiries, "
    "and I can't share sensitive or private information. Please reach out through our official contact page."
)
DEFAULT_FALLBACK_MESSAGE = (
    "I don't have that exact detail in my approved information yet. "
    "Please reach out through our official contact page and our team will be happy to help."
)
DEFAULT_GREETING = (
    "Hi! I can help with questions about our services, open roles & careers, or general inquiries."
)
