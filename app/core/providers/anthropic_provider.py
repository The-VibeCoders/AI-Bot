import base64
from anthropic import Anthropic
from .base import LLMProvider, call_with_rate_limit_headers
from .openai_compatible_provider import _format_native_tool_calls
from typing import Generator


def _to_anthropic_tools(tools: list[dict]) -> list[dict]:
    converted = []
    for entry in tools:
        fn = entry.get("function", {})
        name = fn.get("name")
        if not name:
            continue
        converted.append({
            "name": name,
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    return converted


class AnthropicProvider(LLMProvider):
    supports_vision = True
    supports_native_pdf = True
    supports_native_tools = True

    def _build_media_blocks(self, text: str, media: list[dict]) -> list[dict]:
        blocks: list[dict] = []
        for item in media:
            b64 = base64.standard_b64encode(item["data"]).decode("ascii")
            mime = item["mime_type"]
            if mime == "application/pdf":
                blocks.append({
                    "type": "document",
                    "source": {"type": "base64", "media_type": mime, "data": b64},
                })
            elif mime.startswith("image/"):
                blocks.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": b64},
                })
        blocks.append({"type": "text", "text": text})
        return blocks

    def _do_chat_stream(
        self,
        messages: list,
        stream: bool = True,
        media: list[dict] | None = None,
        tools: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        client = Anthropic(api_key=self.api_key)
        system_parts = []
        clean = []
        for m in messages:
            if m["role"] == "system":
                if m.get("content"):
                    system_parts.append(m["content"])
            else:
                role = "assistant" if m["role"] == "assistant" else "user"
                content = m.get("content", "")
                if clean and clean[-1]["role"] == role:
                    clean[-1]["content"] += f"\n\n{content}"
                else:
                    clean.append({"role": role, "content": content})

        if not clean:
            clean = [{"role": "user", "content": ""}]

        if media and clean[-1]["role"] == "user":
            clean[-1] = {
                "role": "user",
                "content": self._build_media_blocks(clean[-1]["content"], media),
            }

        kwargs = {
            "model": self.model_id,
            "messages": clean,
            "max_tokens": 4096,
            "stream": stream,
        }
        if system_parts:
            kwargs["system"] = "\n\n".join(system_parts)
        if tools:
            ant_tools = _to_anthropic_tools(tools)
            if ant_tools:
                kwargs["tools"] = ant_tools

        response = call_with_rate_limit_headers(self, client.messages, **kwargs)
        if stream:
            tool_buffer: dict[int, dict] = {}
            for event in response:
                etype = getattr(event, "type", None)
                if etype == "content_block_start":
                    cb = getattr(event, "content_block", None)
                    if cb and getattr(cb, "type", None) == "tool_use":
                        idx = getattr(event, "index", len(tool_buffer)) or 0
                        tool_buffer[idx] = {
                            "name": getattr(cb, "name", "") or "",
                            "arguments": "",
                        }
                elif etype == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    text = getattr(delta, "text", None)
                    if text:
                        yield text
                    partial_json = getattr(delta, "partial_json", None)
                    if partial_json is not None:
                        idx = getattr(event, "index", 0) or 0
                        if idx in tool_buffer:
                            tool_buffer[idx]["arguments"] += partial_json
            block = _format_native_tool_calls(tool_buffer)
            if block:
                yield block
        else:
            for block in getattr(response, "content", []) or []:
                text = getattr(block, "text", None)
                if text:
                    yield text

    def is_available(self) -> bool:
        return bool(self.api_key)
