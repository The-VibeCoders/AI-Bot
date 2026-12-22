import base64
from openai import OpenAI
from .base import LLMProvider, call_with_rate_limit_headers
from .openai_compatible_provider import _accumulate_delta_tool_calls, _format_native_tool_calls
from typing import Generator


class OpenAIProvider(LLMProvider):
    supports_vision = True
    supports_native_pdf = False
    supports_native_tools = True

    def _build_media_content(self, text: str, media: list[dict]) -> list[dict]:
        blocks: list[dict] = [{"type": "text", "text": text}]
        for item in media:
            mime = item["mime_type"]
            if mime.startswith("image/"):
                b64 = base64.standard_b64encode(item["data"]).decode("ascii")
                blocks.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                })
        return blocks

    def _do_chat_stream(
        self,
        messages: list,
        stream: bool = True,
        media: list[dict] | None = None,
        tools: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        client = OpenAI(api_key=self.api_key)
        prepared = [dict(m) for m in messages]
        if media:
            for i in range(len(prepared) - 1, -1, -1):
                if prepared[i]["role"] == "user":
                    prepared[i]["content"] = self._build_media_content(prepared[i]["content"], media)
                    break

        req_kwargs = {
            "model": self.model_id,
            "messages": prepared,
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

    def is_available(self) -> bool:
        return bool(self.api_key)
