import base64
from anthropic import Anthropic
from .base import LLMProvider
from typing import Generator


class AnthropicProvider(LLMProvider):
    supports_vision = True
    supports_native_pdf = True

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

        response = client.messages.create(**kwargs)
        if stream:
            for event in response:
                if event.type == "content_block_delta":
                    text = getattr(event.delta, "text", None)
                    if text:
                        yield text
        else:
            for block in getattr(response, "content", []) or []:
                text = getattr(block, "text", None)
                if text:
                    yield text

    def is_available(self) -> bool:
        return bool(self.api_key)
