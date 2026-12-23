import httpx

from website_bot.auth import is_safe_public_url
from website_bot.config import (
    ALLOW_PRIVATE_LLM_URL,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TIMEOUT_SEC,
    MAX_OUTPUT_TOKENS,
)


def generate_reply(
    messages: list[dict],
    max_tokens: int = MAX_OUTPUT_TOKENS,
) -> tuple[str, int]:
    """
    Tool-free OpenAI-compatible chat completion call.
    Returns (reply_text, total_tokens_estimated).
    Never passes tools/functions and never leaks raw upstream keys in errors.
    """
    if not LLM_API_KEY:
        raise RuntimeError("LLM API key is not configured for website_bot.")
    if not ALLOW_PRIVATE_LLM_URL and not is_safe_public_url(LLM_BASE_URL):
        raise RuntimeError("LLM base URL blocked by SSRF policy.")

    url = f"{LLM_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max(64, min(int(max_tokens), 800)),
        "stream": False,
    }
    try:
        with httpx.Client(timeout=LLM_TIMEOUT_SEC) as client:
            resp = client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"Upstream LLM returned status {resp.status_code}.")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return "", 0
        text = (choices[0].get("message", {}).get("content") or "").strip()
        usage = data.get("usage") or {}
        tokens = int(usage.get("total_tokens") or max(1, (len(str(messages)) + len(text)) // 4))
        return text, tokens
    except httpx.TimeoutException as e:
        raise RuntimeError("Upstream LLM timed out.") from e
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError("Upstream LLM request failed.") from e
