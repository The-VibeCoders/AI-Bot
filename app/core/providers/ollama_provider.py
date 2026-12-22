import json
import ollama
from .base import LLMProvider
from .openai_compatible_provider import _format_native_tool_calls
from typing import Generator, Optional, Dict, Any


class OllamaProvider(LLMProvider):
    """Implementation of the Ollama provider for local models."""

    supports_native_tools = True

    def __init__(self, model_id: str, api_key: str = None, base_url: str = None, options: Optional[Dict[str, Any]] = None):
        super().__init__(model_id, api_key, base_url)
        self.options = options or {}

    def _do_chat_stream(
        self,
        messages: list,
        stream: bool = True,
        tools: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        req_kwargs = {
            "model": self.model_id,
            "messages": messages,
            "stream": stream,
            "options": self.options,
        }
        if tools:
            req_kwargs["tools"] = tools

        response = ollama.chat(**req_kwargs)

        if stream:
            tool_buffer: dict[int, dict] = {}
            for chunk in response:
                msg = chunk.message if hasattr(chunk, "message") else chunk.get("message", {})
                token = msg.content if hasattr(msg, "content") else msg.get("content", "")
                if token:
                    yield token
                tcs = getattr(msg, "tool_calls", None) if not isinstance(msg, dict) else msg.get("tool_calls")
                if tcs:
                    for tc in tcs:
                        fn = getattr(tc, "function", None) if not isinstance(tc, dict) else tc.get("function", {})
                        name = getattr(fn, "name", "") if not isinstance(fn, dict) else fn.get("name", "")
                        args = getattr(fn, "arguments", {}) if not isinstance(fn, dict) else fn.get("arguments", {})
                        if name:
                            idx = len(tool_buffer)
                            arg_str = args if isinstance(args, str) else json.dumps(args or {})
                            tool_buffer[idx] = {"name": name, "arguments": arg_str}
            block = _format_native_tool_calls(tool_buffer)
            if block:
                yield block
        else:
            msg = response.message if hasattr(response, "message") else response.get("message", {})
            token = msg.content if hasattr(msg, "content") else msg.get("content", "")
            if token:
                yield token

    def is_available(self) -> bool:
        try:
            models = ollama.list()
            model_list = [m.model if hasattr(m, "model") else m["model"] for m in models]
            return self.model_id in model_list
        except Exception:
            return False
