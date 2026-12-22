from google import genai
from google.genai.types import Content, Part, GenerateContentConfig, HttpOptions
from .base import LLMProvider
from typing import Generator


class GeminiProvider(LLMProvider):
    supports_vision = True
    supports_native_pdf = True

    def _build_parts(self, text: str, media: list[dict] | None = None) -> list[Part]:
        parts: list[Part] = []
        if media:
            for item in media:
                parts.append(Part.from_bytes(data=item["data"], mime_type=item["mime_type"]))
        parts.append(Part(text=text))
        return parts

    def _do_chat_stream(
        self,
        messages: list,
        stream: bool = True,
        media: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        client = genai.Client(
            api_key=self.api_key,
            http_options=HttpOptions(api_version="v1beta"),
        )
        system_parts = []
        clean = []
        for m in messages:
            if m["role"] == "system":
                if m.get("content"):
                    system_parts.append(m["content"])
            else:
                role = "user" if m["role"] == "user" else "model"
                content = m.get("content", "")
                if clean and clean[-1]["role"] == role:
                    clean[-1]["content"] += f"\n\n{content}"
                else:
                    clean.append({"role": role, "content": content})

        config = GenerateContentConfig(system_instruction="\n\n".join(system_parts)) if system_parts else None

        if len(clean) <= 1:
            text = clean[0]["content"] if clean else ""
            contents = self._build_parts(text, media) if media else text
            resp = client.models.generate_content_stream(
                model=self.model_id, contents=contents, config=config
            )
            for chunk in resp:
                if chunk.text:
                    yield chunk.text
        else:
            history = [
                Content(role=m["role"], parts=[Part(text=m["content"])])
                for m in clean[:-1]
            ]
            last = clean[-1]["content"]
            payload = self._build_parts(last, media) if media else last
            chat = client.chats.create(model=self.model_id, history=history, config=config)
            for chunk in chat.send_message_stream(payload):
                if chunk.text:
                    yield chunk.text

    def is_available(self) -> bool:
        return bool(self.api_key)
