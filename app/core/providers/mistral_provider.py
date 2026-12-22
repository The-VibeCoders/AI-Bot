from mistralai.client import Mistral
from .base import LLMProvider
from .openai_compatible_provider import _accumulate_delta_tool_calls, _format_native_tool_calls
from typing import Generator


class MistralProvider(LLMProvider):
    supports_native_tools = True

    def _do_chat_stream(
        self,
        messages: list,
        stream: bool = True,
        tools: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        client = Mistral(api_key=self.api_key)
        chat_messages = [{"role": m["role"], "content": m["content"]} for m in messages]

        req_kwargs = {
            "model": self.model_id,
            "messages": chat_messages,
            "temperature": 0.7,
            "top_p": 0.9,
        }
        if tools:
            req_kwargs["tools"] = tools
            req_kwargs["tool_choice"] = "auto"

        response_stream = client.chat.stream(**req_kwargs)

        tool_buffer: dict[int, dict] = {}
        for event in response_stream:
            data = getattr(event, "data", event)
            choices = getattr(data, "choices", None)
            if not choices:
                continue
            delta = choices[0].delta
            if not delta:
                continue
            if getattr(delta, "content", None):
                yield delta.content
            if getattr(delta, "tool_calls", None):
                _accumulate_delta_tool_calls(tool_buffer, delta.tool_calls)

        block = _format_native_tool_calls(tool_buffer)
        if block:
            yield block

    def is_available(self) -> bool:
        return bool(self.api_key)
