import re
import time
from abc import ABC, abstractmethod
from typing import Generator

# ── Standardized Error Codes ────────────────────────────────────────
AUTH_ERROR = "AUTH_ERROR"
RATE_LIMIT = "RATE_LIMIT"
NETWORK_ERROR = "NETWORK_ERROR"
MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
PROVIDER_UNAVAILABLE = "UNAVAILABLE"
TIMEOUT = "TIMEOUT"
CONTEXT_LENGTH_EXCEEDED = "CONTEXT_TOO_LONG"
UNKNOWN = "UNKNOWN"

# Transient errors worth retrying once
_TRANSIENT_CODES = {RATE_LIMIT, NETWORK_ERROR, TIMEOUT, PROVIDER_UNAVAILABLE}
# Errors that should never be retried
_FATAL_CODES = {AUTH_ERROR, MODEL_NOT_FOUND, CONTEXT_LENGTH_EXCEEDED}


class ProviderError(Exception):
    def __init__(self, message: str, code: str = UNKNOWN, provider: str = ""):
        self.code = code
        self.provider = provider
        prefix = f"[{code}]"
        if provider:
            prefix += f" {provider}"
        super().__init__(f"{prefix}: {message}")

    @property
    def is_transient(self) -> bool:
        return self.code in _TRANSIENT_CODES

    @property
    def is_fatal(self) -> bool:
        return self.code in _FATAL_CODES


_SENSITIVE_PATTERNS = re.compile(
    r'(?:sk-[a-zA-Z0-9]{20,}|api[_-]?key[=:]\s*["\']?[a-zA-Z0-9_\-]{16,}|key["\']?\s*:\s*["\'][a-zA-Z0-9_\-]{16,}|bearer\s+[a-zA-Z0-9_\-]{20,})',
    re.IGNORECASE,
)


def sanitize_error(msg: str) -> str:
    """Strip API keys and other sensitive patterns from error messages."""
    return _SENSITIVE_PATTERNS.sub("***REDACTED***", str(msg))


def classify_error(exc: Exception, provider_name: str = "") -> ProviderError:
    """Wrap any exception into a classified ProviderError."""
    raw = str(exc)
    safe = sanitize_error(raw)
    low = raw.lower()
    code = UNKNOWN

    if any(t in low for t in ("401", "unauthorized", "403", "forbidden", "api key", "auth")):
        code = AUTH_ERROR
    elif any(t in low for t in ("429", "rate limit", "too many requests", "quota")):
        code = RATE_LIMIT
    elif any(t in low for t in ("timeout", "timed out")):
        code = TIMEOUT
    elif any(t in low for t in ("connection", "dns", "econnrefused", "econnreset", "network", "resolve")):
        code = NETWORK_ERROR
    elif any(t in low for t in ("model not found", "not found", "404")):
        code = MODEL_NOT_FOUND
    elif any(t in low for t in ("context length", "too many tokens", "maximum context", "token limit")):
        code = CONTEXT_LENGTH_EXCEEDED
    elif any(t in low for t in ("not available", "not running", "refused", "unavailable", "503")):
        code = PROVIDER_UNAVAILABLE

    return ProviderError(safe, code=code, provider=provider_name)


def call_with_rate_limit_headers(provider: "LLMProvider", resource, **kwargs):
    """Use SDK .with_raw_response.create() when available to capture live rate-limit headers."""
    provider.last_rate_limit_headers = {}
    raw_resource = getattr(resource, "with_raw_response", None)
    if (
        raw_resource is not None
        and callable(getattr(raw_resource, "create", None))
        and not hasattr(raw_resource, "_mock_return_value")
    ):
        raw_resp = raw_resource.create(**kwargs)
        headers = getattr(raw_resp, "headers", None)
        if headers:
            provider.last_rate_limit_headers = {
                str(k): str(v)
                for k, v in dict(headers).items()
                if "ratelimit" in str(k).lower() or str(k).lower() == "retry-after"
            }
        return raw_resp.parse()
    return resource.create(**kwargs)


class LLMProvider(ABC):
    """Abstract Base Class for all LLM Providers (Local or Cloud)."""

    supports_vision: bool = False
    supports_native_pdf: bool = False
    supports_native_tools: bool = False

    def __init__(self, model_id: str, api_key: str = None, base_url: str = None):
        self.model_id = model_id
        self.api_key = api_key
        self.base_url = base_url
        self.last_rate_limit_headers: dict[str, str] = {}

    @abstractmethod
    def _do_chat_stream(self, messages: list, stream: bool = True) -> Generator[str, None, None]:
        """Actual chat implementation — subclasses override this."""
        pass

    def chat_stream(
        self,
        messages: list,
        stream: bool = True,
        max_retries: int = 2,
        media: list[dict] | None = None,
        tools: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        """Wrapper with error classification and transient retry (before first token)."""
        for attempt in range(max_retries + 1):
            emitted = False
            try:
                kwargs = {}
                if media:
                    kwargs["media"] = media
                if tools and self.supports_native_tools:
                    kwargs["tools"] = tools
                gen = self._do_chat_stream(messages, stream, **kwargs)
                for chunk in gen:
                    emitted = True
                    yield chunk
                return
            except ProviderError as e:
                if not emitted and e.is_transient and attempt < max_retries:
                    time.sleep(1.0 * (2 ** attempt))
                    continue
                raise
            except Exception as e:
                err = classify_error(e, self.__class__.__name__)
                if not emitted and err.is_transient and attempt < max_retries:
                    time.sleep(1.0 * (2 ** attempt))
                    continue
                raise err from e

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is configured correctly and available."""
        pass
