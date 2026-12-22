import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.providers.anthropic_provider import AnthropicProvider
from app.core.providers.cohere_provider import CohereProvider
from app.core.providers.gemini_provider import GeminiProvider
from app.core.providers.mistral_provider import MistralProvider
from app.core.providers.ollama_provider import OllamaProvider

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {"filepath": {"type": "string"}, "content": {"type": "string"}},
                "required": ["filepath", "content"],
            },
        },
    }
]


class TestAllNativeToolProviders(unittest.TestCase):
    def test_anthropic_native_tool_stream(self):
        events = [
            SimpleNamespace(type="content_block_start", index=0, content_block=SimpleNamespace(type="tool_use", name="write_file")),
            SimpleNamespace(type="content_block_delta", index=0, delta=SimpleNamespace(partial_json='{"filepath": "a.py",')),
            SimpleNamespace(type="content_block_delta", index=0, delta=SimpleNamespace(partial_json=' "content": "x=1"}')),
        ]
        fake_client = MagicMock()
        fake_client.messages.create.return_value = iter(events)
        with patch("app.core.providers.anthropic_provider.Anthropic", return_value=fake_client):
            out = "".join(AnthropicProvider("claude-sonnet-4-20250514", api_key="k").chat_stream([{"role": "user", "content": "hi"}], tools=SAMPLE_TOOLS))
        sent_tools = fake_client.messages.create.call_args.kwargs["tools"]
        self.assertEqual(sent_tools[0]["name"], "write_file")
        self.assertIn("input_schema", sent_tools[0])
        self.assertIn('"name": "write_file"', out)
        self.assertIn("a.py", out)

    def test_gemini_native_tool_stream(self):
        fake_client = MagicMock()
        fake_fc = SimpleNamespace(name="write_file", args={"filepath": "g.py", "content": "pass"})
        fake_client.models.generate_content_stream.return_value = iter([SimpleNamespace(text=None, function_calls=[fake_fc])])
        with patch("app.core.providers.gemini_provider.genai.Client", return_value=fake_client):
            out = "".join(GeminiProvider("gemini-2.5-flash", api_key="k").chat_stream([{"role": "user", "content": "hi"}], tools=SAMPLE_TOOLS))
        cfg = fake_client.models.generate_content_stream.call_args.kwargs["config"]
        self.assertEqual(len(cfg.tools), 1)
        self.assertIn('"name": "write_file"', out)
        self.assertIn("g.py", out)

    def test_mistral_native_tool_stream(self):
        events = [
            SimpleNamespace(data=SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(index=0, function=SimpleNamespace(name="write_file", arguments='{"filepath":"m.py","content":"1"}'))],
            ))])),
        ]
        fake_client = MagicMock()
        fake_client.chat.stream.return_value = iter(events)
        with patch("app.core.providers.mistral_provider.Mistral", return_value=fake_client):
            out = "".join(MistralProvider("mistral-small-latest", api_key="k").chat_stream([{"role": "user", "content": "hi"}], tools=SAMPLE_TOOLS))
        self.assertEqual(fake_client.chat.stream.call_args.kwargs["tools"], SAMPLE_TOOLS)
        self.assertIn("m.py", out)

    def test_cohere_native_tool_stream(self):
        events = [
            SimpleNamespace(type="tool-call-start", index=0, delta=SimpleNamespace(message=SimpleNamespace(tool_calls=SimpleNamespace(function=SimpleNamespace(name="write_file", arguments='{"filepath":'))))),
            SimpleNamespace(type="tool-call-delta", index=0, delta=SimpleNamespace(message=SimpleNamespace(tool_calls=SimpleNamespace(function=SimpleNamespace(arguments='"c.py","content":"2"}'))))),
        ]
        fake_client = MagicMock()
        fake_client.chat_stream.return_value = iter(events)
        with patch("app.core.providers.cohere_provider.cohere.ClientV2", return_value=fake_client):
            out = "".join(CohereProvider("command-r-plus", api_key="k").chat_stream([{"role": "user", "content": "hi"}], tools=SAMPLE_TOOLS))
        self.assertEqual(fake_client.chat_stream.call_args.kwargs["tools"], SAMPLE_TOOLS)
        self.assertIn("c.py", out)

    def test_ollama_native_tool_stream(self):
        chunk = SimpleNamespace(message=SimpleNamespace(
            content="",
            tool_calls=[SimpleNamespace(function=SimpleNamespace(name="write_file", arguments={"filepath": "o.py", "content": "3"}))],
        ))
        with patch("app.core.providers.ollama_provider.ollama.chat", return_value=iter([chunk])) as chat_mock:
            out = "".join(OllamaProvider("llama3.2").chat_stream([{"role": "user", "content": "hi"}], tools=SAMPLE_TOOLS))
        self.assertEqual(chat_mock.call_args.kwargs["tools"], SAMPLE_TOOLS)
        self.assertIn("o.py", out)


if __name__ == "__main__":
    unittest.main()
