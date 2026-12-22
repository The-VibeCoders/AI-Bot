import cohere
from .base import LLMProvider
from .openai_compatible_provider import _format_native_tool_calls
from typing import Generator


class CohereProvider(LLMProvider):
    supports_native_tools = True

    def _do_chat_stream(
        self,
        messages: list,
        stream: bool = True,
        tools: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        client = cohere.ClientV2(api_key=self.api_key)
        chat_messages = [{"role": m["role"], "content": m["content"]} for m in messages]

        req_kwargs = {
            "model": self.model_id,
            "messages": chat_messages,
            "temperature": 0.7,
            "max_tokens": 4096,
        }
        if tools:
            req_kwargs["tools"] = tools

        response_stream = client.chat_stream(**req_kwargs)

        tool_buffer: dict[int, dict] = {}
        for event in response_stream:
            etype = getattr(event, "type", None)
            if etype == "content-delta":
                delta = getattr(event, "delta", None)
                msg = getattr(delta, "message", None)
                content = getattr(msg, "content", None)
                text = getattr(content, "text", None)
                if text:
                    yield text
            elif etype == "tool-call-start":
                idx = getattr(event, "index", len(tool_buffer)) or 0
                delta = getattr(event, "delta", None)
                msg = getattr(delta, "message", None)
                tc = getattr(msg, "tool_calls", None)
                fn = getattr(tc, "function", None)
                if fn:
                    tool_buffer[idx] = {
                        "name": getattr(fn, "name", "") or "",
                        "arguments": getattr(fn, "arguments", "") or "",
                    }
            elif etype == "tool-call-delta":
                idx = getattr(event, "index", 0) or 0
                delta = getattr(event, "delta", None)
                msg = getattr(delta, "message", None)
                tc = getattr(msg, "tool_calls", None)
                fn = getattr(tc, "function", None)
                if fn and getattr(fn, "arguments", None) and idx in tool_buffer:
                    tool_buffer[idx]["arguments"] += fn.arguments

        block = _format_native_tool_calls(tool_buffer)
        if block:
            yield block

    def is_available(self) -> bool:
        return bool(self.api_key)
