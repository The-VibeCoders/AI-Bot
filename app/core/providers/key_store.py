import json
import os
import tempfile
import threading
from cryptography.fernet import Fernet, InvalidToken
from app.core.config import BASE_DIR

KEYS_FILE = os.getenv("DOREMON_KEYS_PATH") or os.path.join(BASE_DIR, "provider_keys.json")
KEY_FILE = os.getenv("DOREMON_SECRET_KEY_PATH") or os.path.join(BASE_DIR, ".secret_key")
_LOCK = threading.RLock()

# Cloud deployment env-var fallbacks (used when not stored in provider_keys.json,
# so Render/Railway/Docker restarts keep working without re-entering keys in the UI).
ENV_PROVIDER_DEFAULTS = {
    "openai": {
        "env_vars": ("OPENAI_API_KEY",),
        "type": "openai",
        "base_url": None,
        "models_env": "OPENAI_MODELS",
        "default_models": ("gpt-4o-mini", "gpt-4o"),
    },
    "anthropic": {
        "env_vars": ("ANTHROPIC_API_KEY",),
        "type": "anthropic",
        "base_url": None,
        "models_env": "ANTHROPIC_MODELS",
        "default_models": ("claude-3-5-sonnet-latest",),
    },
    "gemini": {
        "env_vars": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "type": "gemini",
        "base_url": None,
        "models_env": "GEMINI_MODELS",
        "default_models": ("gemini-2.0-flash",),
    },
    "groq": {
        "env_vars": ("GROQ_API_KEY",),
        "type": "openai_compatible",
        "base_url": "https://api.groq.com/openai/v1",
        "models_env": "GROQ_MODELS",
        "default_models": ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"),
    },
    "openrouter": {
        "env_vars": ("OPENROUTER_API_KEY",),
        "type": "openai_compatible",
        "base_url": "https://openrouter.ai/api/v1",
        "models_env": "OPENROUTER_MODELS",
        "default_models": ("openrouter/free",),
    },
    "deepseek": {
        "env_vars": ("DEEPSEEK_API_KEY",),
        "type": "openai_compatible",
        "base_url": "https://api.deepseek.com/v1",
        "models_env": "DEEPSEEK_MODELS",
        "default_models": ("deepseek-chat",),
    },
    "mistral": {
        "env_vars": ("MISTRAL_API_KEY",),
        "type": "mistral",
        "base_url": None,
        "models_env": "MISTRAL_MODELS",
        "default_models": ("mistral-small-latest",),
    },
    "cohere": {
        "env_vars": ("COHERE_API_KEY",),
        "type": "cohere",
        "base_url": None,
        "models_env": "COHERE_MODELS",
        "default_models": ("command-r-plus",),
    },
}


def _env_key_for_provider(provider: str) -> str | None:
    cfg = ENV_PROVIDER_DEFAULTS.get(provider)
    if not cfg:
        return None
    for env_name in cfg["env_vars"]:
        val = (os.getenv(env_name) or "").strip()
        if val:
            return val
    return None


def _env_models_for_provider(provider: str) -> list[str]:
    cfg = ENV_PROVIDER_DEFAULTS.get(provider)
    if not cfg:
        return []
    raw = (os.getenv(cfg["models_env"]) or "").strip()
    if raw:
        return [m.strip() for m in raw.split(",") if m.strip()]
    return list(cfg["default_models"])

DEFAULT_PROVIDERS = {
    "openai": {"type": "openai", "base_url": None, "options": {}},
    "anthropic": {"type": "anthropic", "base_url": None, "options": {}},
    "gemini": {"type": "gemini", "base_url": None, "options": {}},
    "mistral": {"type": "mistral", "base_url": None, "options": {}},
    "cohere": {"type": "cohere", "base_url": None, "options": {}},
}


def _chmod_private(path: str):
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _atomic_write_bytes(path: str, content: bytes):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        _chmod_private(tmp_path)
        os.replace(tmp_path, path)
        _chmod_private(path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _get_cipher() -> Fernet:
    with _LOCK:
        if os.path.exists(KEY_FILE):
            _chmod_private(KEY_FILE)
            with open(KEY_FILE, "rb") as f:
                key = f.read()
        else:
            key = Fernet.generate_key()
            _atomic_write_bytes(KEY_FILE, key)
        return Fernet(key)


def _encrypt(plaintext: str) -> str:
    if not plaintext:
        return ""
    return _get_cipher().encrypt(plaintext.encode()).decode()


def _decrypt(ciphertext: str) -> str:
    if not ciphertext:
        return ""
    try:
        return _get_cipher().decrypt(ciphertext.encode()).decode()
    except (InvalidToken, ValueError) as e:
        raise ValueError("Failed to decrypt stored API key") from e


def _load():
    with _LOCK:
        if os.path.exists(KEYS_FILE):
            with open(KEYS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"providers": {}, "model_map": {}}


def _save(data):
    with _LOCK:
        payload = json.dumps(data, indent=2).encode("utf-8")
        _atomic_write_bytes(KEYS_FILE, payload)


def save_provider(provider: str, provider_type: str, api_key: str, base_url: str = None):
    cleaned_key = (api_key or "").strip()
    with _LOCK:
        data = _load()
        providers = data.setdefault("providers", {})
        providers[provider] = {
            "type": provider_type,
            "api_key": _encrypt(cleaned_key) if cleaned_key else "",
            "base_url": (base_url or "").strip() or None,
            "models": providers.get(provider, {}).get("models", []),
        }
        _save(data)


def remove_provider(provider: str) -> bool:
    with _LOCK:
        data = _load()
        providers = data.get("providers", {})
        if provider not in providers:
            return False
        model_map = data.get("model_map", {})
        for model in providers[provider].get("models", []):
            model_map.pop(model, None)
        del providers[provider]
        _save(data)
        return True


def get_provider_info(provider: str) -> dict | None:
    data = _load()
    stored = data.get("providers", {}).get(provider)
    if stored:
        return stored
    if _env_key_for_provider(provider):
        cfg = ENV_PROVIDER_DEFAULTS[provider]
        return {
            "type": cfg["type"],
            "base_url": cfg["base_url"],
            "api_key": "",
            "models": _env_models_for_provider(provider),
            "source": "env",
        }
    return None


def get_key(provider: str) -> str | None:
    info = _load().get("providers", {}).get(provider)
    if info:
        dec = (_decrypt(info.get("api_key", "")) or "").strip()
        if dec:
            return dec
    return _env_key_for_provider(provider)


def get_base_url(provider: str) -> str | None:
    info = get_provider_info(provider)
    return info.get("base_url") if info else None


def get_provider_type(provider: str) -> str | None:
    info = get_provider_info(provider)
    return info.get("type") if info else None


def save_key(provider: str, model_id: str, api_key: str = None):
    with _LOCK:
        data = _load()
        providers = data.setdefault("providers", {})
        if provider not in providers:
            defaults = DEFAULT_PROVIDERS.get(provider, {"type": "openai_compatible", "base_url": None})
            cleaned_key = (api_key or "").strip()
            providers[provider] = {**defaults, "api_key": _encrypt(cleaned_key) if cleaned_key else "", "models": []}
        else:
            cleaned_key = (api_key or "").strip()
            if cleaned_key:
                providers[provider]["api_key"] = _encrypt(cleaned_key)
        if model_id not in providers[provider]["models"]:
            providers[provider]["models"].append(model_id)
        data.setdefault("model_map", {})[model_id] = provider
        _save(data)


def get_provider_for_model(model_id: str) -> str | None:
    data = _load()
    found = data.get("model_map", {}).get(model_id)
    if found:
        return found
    for provider in ENV_PROVIDER_DEFAULTS:
        if _env_key_for_provider(provider) and model_id in _env_models_for_provider(provider):
            return provider
    return None


def list_cloud_models() -> list[dict]:
    data = _load()
    result = []
    seen: set[tuple[str, str]] = set()
    for provider, info in data.get("providers", {}).items():
        for m in info.get("models", []):
            result.append({"model": m, "provider": provider})
            seen.add((provider, m))
    for provider in ENV_PROVIDER_DEFAULTS:
        if not _env_key_for_provider(provider):
            continue
        stored = data.get("providers", {}).get(provider)
        if not stored or (not stored.get("models") and not (stored.get("api_key") or "").strip()):
            for m in _env_models_for_provider(provider):
                if (provider, m) not in seen:
                    result.append({"model": m, "provider": provider})
                    seen.add((provider, m))
    return result


def remove_model(model_id: str) -> bool:
    with _LOCK:
        data = _load()
        model_map = data.get("model_map", {})
        provider = model_map.pop(model_id, None)
        if provider:
            providers = data.get("providers", {})
            if provider in providers:
                models = providers[provider]["models"]
                if model_id in models:
                    models.remove(model_id)
            _save(data)
            return True
        return False


def list_providers() -> list[dict]:
    data = _load()
    providers = data.get("providers", {})
    out = [{"name": k, "type": v.get("type", "unknown"), "base_url": v.get("base_url"), "models": v.get("models", [])} for k, v in providers.items()]
    for name, cfg in ENV_PROVIDER_DEFAULTS.items():
        if name not in providers and _env_key_for_provider(name):
            out.append({
                "name": name,
                "type": cfg["type"],
                "base_url": cfg["base_url"],
                "models": _env_models_for_provider(name),
                "source": "env",
            })
    out.append({"name": "ollama", "type": "ollama", "base_url": None, "models": []})
    return out


def detect_models(provider_type: str, api_key: str, base_url: str = None) -> list[str]:
    try:
        if provider_type == "openai":
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            return [m.id for m in client.models.list() if m.id.startswith(("gpt-", "o"))]

        elif provider_type == "anthropic":
            import httpx
            headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
            r = httpx.get("https://api.anthropic.com/v1/models", headers=headers, timeout=15)
            r.raise_for_status()
            data = r.json()
            return [m["id"] for m in data.get("data", [])]

        elif provider_type == "gemini":
            from google import genai
            client = genai.Client(api_key=api_key)
            models = client.models.list()
            return [m.name.replace("models/", "") for m in models
                    if m.supported_actions and "generateContent" in m.supported_actions]

        elif provider_type == "mistral":
            from mistralai.client import Mistral
            client = Mistral(api_key=api_key)
            resp = client.models.list()
            return [m.id for m in (resp.data or [])]

        elif provider_type == "cohere":
            import cohere
            client = cohere.ClientV2(api_key=api_key)
            resp = client.models.list()
            return [m.name for m in (resp.models or []) if getattr(m, "name", None)]

        elif provider_type == "openai_compatible":
            if not base_url:
                return []
            from openai import OpenAI
            client = OpenAI(api_key=api_key, base_url=base_url)
            return [m.id for m in client.models.list()]

    except Exception as e:
        raise Exception(f"Model detection failed: {e}")
    return []
