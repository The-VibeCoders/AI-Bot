from mistralai.client import Mistral
from .base import LLMProvider
from typing import Generator


class MistralProvider(LLMProvider):
    def _do_chat_stream(self, messages: list, stream: bool = True) -> Generator[str, None, None]:
        client = Mistral(api_key=self.api_key)
        chat_messages = [{"role": m["role"], "content": m["content"]} for m in messages]

        response_stream = client.chat.stream(
            model=self.model_id,
            messages=chat_messages,
            temperature=0.7,
            top_p=0.9,
        )

        for event in response_stream:
            data = getattr(event, "data", event)
            choices = getattr(data, "choices", None)
            if choices and choices[0].delta and choices[0].delta.content:
                yield choices[0].delta.content

    def is_available(self) -> bool:
        return bool(self.api_key)
