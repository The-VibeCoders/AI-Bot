import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.providers.anthropic_provider import AnthropicProvider
from app.core.providers.cohere_provider import CohereProvider
from app.core.providers.gemini_provider import GeminiProvider
from app.core.providers.mistral_provider import MistralProvider
from app.core.providers.openai_compatible_provider import OpenAICompatibleProvider
from app.core.providers.openai_provider import OpenAIProvider


class TestCloudProviders(unittest.TestCase):
    def test_openai_and_compatible_skip_empty_choices(self):
        chunks = [
            SimpleNamespace(choices=[]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Groq"))]),
        ]
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = iter(chunks)

        with patch("app.core.providers.openai_provider.OpenAI", return_value=fake_client):
            self.assertEqual(
                "".join(OpenAIProvider("gpt-4o", api_key="k")._do_chat_stream([{"role": "user", "content": "hi"}])),
                "Hello Groq",
            )

        fake_client.chat.completions.create.return_value = iter(chunks)
        with patch("app.core.providers.openai_compatible_provider.OpenAI", return_value=fake_client) as oai_cls:
            out = "".join(
                OpenAICompatibleProvider(
                    "llama-3.3-70b-versatile",
                    api_key="k",
                    base_url="https://api.groq.com/openai/v1",
                )._do_chat_stream([{"role": "user", "content": "hi"}])
            )
            self.assertEqual(out, "Hello Groq")
            oai_cls.assert_called_once_with(api_key="k", base_url="https://api.groq.com/openai/v1")

    def test_anthropic_merges_system_and_ignores_non_text_deltas(self):
        events = [
            SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(thinking="hmm")),
            SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(text="Hi from Claude")),
        ]
        fake_client = MagicMock()
        fake_client.messages.create.return_value = iter(events)

        with patch("app.core.providers.anthropic_provider.Anthropic", return_value=fake_client):
            out = "".join(
                AnthropicProvider("claude-sonnet-4-20250514", api_key="k")._do_chat_stream([
                    {"role": "system", "content": "sys1"},
                    {"role": "user", "content": "u1"},
                    {"role": "system", "content": "sys2"},
                    {"role": "user", "content": "u2"},
                ])
            )
        self.assertEqual(out, "Hi from Claude")
        kwargs = fake_client.messages.create.call_args.kwargs
        self.assertEqual(kwargs["system"], "sys1\n\nsys2")
        self.assertEqual(kwargs["messages"], [{"role": "user", "content": "u1\n\nu2"}])

    def test_anthropic_omits_system_when_absent(self):
        fake_client = MagicMock()
        fake_client.messages.create.return_value = iter([])
        with patch("app.core.providers.anthropic_provider.Anthropic", return_value=fake_client):
            list(AnthropicProvider("claude-sonnet-4-20250514", api_key="k")._do_chat_stream([{"role": "user", "content": "hi"}]))
        self.assertNotIn("system", fake_client.messages.create.call_args.kwargs)

    def test_gemini_merges_system_and_consecutive_roles(self):
        fake_client = MagicMock()
        fake_chat = MagicMock()
        fake_chat.send_message_stream.return_value = iter([SimpleNamespace(text="Hi from Gemini")])
        fake_client.chats.create.return_value = fake_chat

        with patch("app.core.providers.gemini_provider.genai.Client", return_value=fake_client) as client_cls:
            out = "".join(
                GeminiProvider("gemini-2.5-flash", api_key="k")._do_chat_stream([
                    {"role": "system", "content": "sys1"},
                    {"role": "user", "content": "hello"},
                    {"role": "user", "content": "follow up"},
                    {"role": "assistant", "content": "reply"},
                    {"role": "system", "content": "sys2"},
                    {"role": "user", "content": "final"},
                ])
            )
        self.assertEqual(out, "Hi from Gemini")
        self.assertEqual(client_cls.call_args.kwargs["http_options"].api_version, "v1beta")
        cfg = fake_client.chats.create.call_args.kwargs["config"]
        self.assertEqual(cfg.system_instruction, "sys1\n\nsys2")
        history = fake_client.chats.create.call_args.kwargs["history"]
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].role, "user")
        self.assertEqual(history[1].role, "model")

    def test_mistral_reads_event_data_choices(self):
        events = [
            SimpleNamespace(data=SimpleNamespace(choices=[])),
            SimpleNamespace(data=SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hi from Mistral"))])),
        ]
        fake_client = MagicMock()
        fake_client.chat.stream.return_value = iter(events)
        with patch("app.core.providers.mistral_provider.Mistral", return_value=fake_client):
            out = "".join(MistralProvider("mistral-small-latest", api_key="k")._do_chat_stream([{"role": "user", "content": "hi"}]))
        self.assertEqual(out, "Hi from Mistral")

    def test_cohere_uses_v2_chat_stream(self):
        events = [
            SimpleNamespace(type="message-start"),
            SimpleNamespace(type="content-delta", delta=SimpleNamespace(message=SimpleNamespace(content=SimpleNamespace(text="Hi from Cohere")))),
            SimpleNamespace(type="message-end"),
        ]
        fake_client = MagicMock()
        fake_client.chat_stream.return_value = iter(events)
        with patch("app.core.providers.cohere_provider.cohere.ClientV2", return_value=fake_client):
            out = "".join(
                CohereProvider("command-r-plus", api_key="k")._do_chat_stream([
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": "hi"},
                ])
            )
        self.assertEqual(out, "Hi from Cohere")
        sent_messages = fake_client.chat_stream.call_args.kwargs["messages"]
        self.assertEqual(sent_messages[0]["role"], "system")


if __name__ == "__main__":
    unittest.main()
