import cohere
from .base import LLMProvider
from typing import Generator


class CohereProvider(LLMProvider):
    def _do_chat_stream(self, messages: list, stream: bool = True) -> Generator[str, None, None]:
        client = cohere.ClientV2(api_key=self.api_key)
        chat_messages = [{"role": m["role"], "content": m["content"]} for m in messages]

        response_stream = client.chat_stream(
            model=self.model_id,
            messages=chat_messages,
            temperature=0.7,
            max_tokens=4096,
        )

        for event in response_stream:
            if getattr(event, "type", None) == "content-delta":
                delta = getattr(event, "delta", None)
                msg = getattr(delta, "message", None)
                content = getattr(msg, "content", None)
                text = getattr(content, "text", None)
                if text:
                    yield text

    def is_available(self) -> bool:
        return bool(self.api_key)
