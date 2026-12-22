import json
from google import genai
from google.genai.types import (
    Content,
    FunctionDeclaration,
    GenerateContentConfig,
    HttpOptions,
    Part,
    Tool,
)
from .base import LLMProvider
from .openai_compatible_provider import _format_native_tool_calls
from typing import Generator


def _to_gemini_tools(tools: list[dict]) -> list[Tool]:
    decls = []
    for entry in tools:
        fn = entry.get("function", {})
        name = fn.get("name")
        if not name:
            continue
        decls.append(
            FunctionDeclaration(
                name=name,
                description=fn.get("description", ""),
                parameters_json_schema=fn.get("parameters", {"type": "object", "properties": {}}),
            )
        )
    return [Tool(function_declarations=decls)] if decls else []


def _extract_gemini_function_calls(chunk, tool_buffer: dict[int, dict]):
    fcs = getattr(chunk, "function_calls", None)
    if fcs:
        for fc in fcs:
            name = getattr(fc, "name", "") or ""
            args = getattr(fc, "args", None) or {}
            if name:
                idx = len(tool_buffer)
                tool_buffer[idx] = {"name": name, "arguments": json.dumps(dict(args))}


class GeminiProvider(LLMProvider):
    supports_vision = True
    supports_native_pdf = True
    supports_native_tools = True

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
        tools: list[dict] | None = None,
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

        cfg_kwargs = {}
        if system_parts:
            cfg_kwargs["system_instruction"] = "\n\n".join(system_parts)
        if tools:
            g_tools = _to_gemini_tools(tools)
            if g_tools:
                cfg_kwargs["tools"] = g_tools
        config = GenerateContentConfig(**cfg_kwargs) if cfg_kwargs else None

        tool_buffer: dict[int, dict] = {}
        if len(clean) <= 1:
            text = clean[0]["content"] if clean else ""
            contents = self._build_parts(text, media) if media else text
            resp = client.models.generate_content_stream(
                model=self.model_id, contents=contents, config=config
            )
            for chunk in resp:
                if getattr(chunk, "text", None):
                    yield chunk.text
                _extract_gemini_function_calls(chunk, tool_buffer)
        else:
            history = [
                Content(role=m["role"], parts=[Part(text=m["content"])])
                for m in clean[:-1]
            ]
            last = clean[-1]["content"]
            payload = self._build_parts(last, media) if media else last
            chat = client.chats.create(model=self.model_id, history=history, config=config)
            for chunk in chat.send_message_stream(payload):
                if getattr(chunk, "text", None):
                    yield chunk.text
                _extract_gemini_function_calls(chunk, tool_buffer)

        block = _format_native_tool_calls(tool_buffer)
        if block:
            yield block

    def is_available(self) -> bool:
        return bool(self.api_key)
