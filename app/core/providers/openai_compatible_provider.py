import json
from openai import OpenAI
from .base import AUTH_ERROR, LLMProvider, ProviderError, call_with_rate_limit_headers
from typing import Generator


def _format_native_tool_calls(tool_buffer: dict[int, dict]) -> str | None:
    """Convert accumulated OpenAI-format delta.tool_calls into a tool_call JSON block."""
    if not tool_buffer:
        return None
    calls = []
    for idx in sorted(tool_buffer):
        entry = tool_buffer[idx]
        name = entry.get("name", "").strip()
        if not name:
            continue
        raw_args = entry.get("arguments", "") or "{}"
        try:
            args = json.loads(raw_args)
            if not isinstance(args, dict):
                args = {}
        except json.JSONDecodeError:
            args = {}
        calls.append({"name": name, "arguments": args})
    if not calls:
        return None
    return f"\n```tool_call\n{json.dumps(calls)}\n```\n"


def _accumulate_delta_tool_calls(tool_buffer: dict[int, dict], delta_tool_calls):
    for tc in delta_tool_calls:
        idx = getattr(tc, "index", 0) or 0
        slot = tool_buffer.setdefault(idx, {"name": "", "arguments": ""})
        fn = getattr(tc, "function", None)
        if fn is not None:
            if getattr(fn, "name", None):
                slot["name"] += fn.name
            if getattr(fn, "arguments", None):
                slot["arguments"] += fn.arguments


class OpenAICompatibleProvider(LLMProvider):
    supports_native_tools = True

    def __init__(self, model_id: str, api_key: str = None, base_url: str = None):
        super().__init__(model_id, api_key, base_url)

    def _do_chat_stream(
        self,
        messages: list,
        stream: bool = True,
        tools: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        cleaned_key = (self.api_key or "").strip()
        if not cleaned_key:
            raise ProviderError(
                "API key is missing for this provider. Add it in Settings -> Providers or set the provider's API key env var (e.g. GROQ_API_KEY / OPENROUTER_API_KEY).",
                code=AUTH_ERROR,
                provider=self.__class__.__name__,
            )
        kwargs = {"api_key": cleaned_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        client = OpenAI(**kwargs)

        req_kwargs = {
            "model": self.model_id,
            "messages": messages,
            "stream": stream,
        }
        if tools:
            req_kwargs["tools"] = tools
            req_kwargs["tool_choice"] = "auto"

        response = call_with_rate_limit_headers(self, client.chat.completions, **req_kwargs)
        if stream:
            tool_buffer: dict[int, dict] = {}
            for chunk in response:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if not delta:
                    continue
                if getattr(delta, "content", None):
                    yield delta.content
                if getattr(delta, "tool_calls", None):
                    _accumulate_delta_tool_calls(tool_buffer, delta.tool_calls)
            block = _format_native_tool_calls(tool_buffer)
            if block:
                yield block
        else:
            if response.choices:
                msg = response.choices[0].message
                if getattr(msg, "content", None):
                    yield msg.content
                if getattr(msg, "tool_calls", None):
                    tool_buffer = {}
                    for i, tc in enumerate(msg.tool_calls):
                        fn = getattr(tc, "function", None)
                        if fn:
                            tool_buffer[i] = {
                                "name": getattr(fn, "name", "") or "",
                                "arguments": getattr(fn, "arguments", "") or "{}",
                            }
                    block = _format_native_tool_calls(tool_buffer)
                    if block:
                        yield block

    def is_available(self) -> bool:
        return bool(self.api_key)
