import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.agent import LocalDoremonMaster
from app.core.providers.openai_compatible_provider import OpenAICompatibleProvider
from app.core.providers.openai_provider import OpenAIProvider
from app.core.understanding import strip_tool_call_blocks
from app.personalities.coding_agent import CodingAgentPersonality


class TestNativeToolCalls(unittest.TestCase):
    def test_openai_compatible_passes_tools_and_accumulates_streamed_calls(self):
        chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Creating SVG...", tool_calls=None))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(index=0, function=SimpleNamespace(name="write_", arguments='{"filepath": "svg_maker.html",'))],
            ))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(index=0, function=SimpleNamespace(name="file", arguments=' "content": "<svg></svg>"}'))],
            ))]),
        ]
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = iter(chunks)

        tools = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}}]
        provider = OpenAICompatibleProvider("llama-3.3-70b-versatile", api_key="k", base_url="https://api.groq.com/openai/v1")
        with patch("app.core.providers.openai_compatible_provider.OpenAI", return_value=fake_client):
            out = "".join(provider.chat_stream([{"role": "user", "content": "make svg maker"}], tools=tools))

        req = fake_client.chat.completions.create.call_args.kwargs
        self.assertEqual(req["tools"], tools)
        self.assertEqual(req["tool_choice"], "auto")
        self.assertIn("Creating SVG...", out)
        self.assertIn('"name": "write_file"', out)
        self.assertIn("svg_maker.html", out)
        self.assertEqual(strip_tool_call_blocks(out), "Creating SVG...")

    def test_openai_provider_passes_tools(self):
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = iter([])
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
        provider = OpenAIProvider("gpt-4o", api_key="k")
        with patch("app.core.providers.openai_provider.OpenAI", return_value=fake_client):
            list(provider.chat_stream([{"role": "user", "content": "hi"}], tools=tools))
        req = fake_client.chat.completions.create.call_args.kwargs
        self.assertEqual(req["tools"], tools)
        self.assertEqual(req["tool_choice"], "auto")

    def test_agent_breaks_duplicate_tool_loop_and_uses_user_role_for_results(self):
        class _LoopingProvider:
            supports_native_tools = True
            supports_vision = False
            supports_native_pdf = False

            def __init__(self):
                self.seen_contexts = []

            def chat_stream(self, messages, stream=True, media=None, tools=None):
                self.seen_contexts.append(list(messages))
                yield '\n```tool_call\n[{"name": "list_directory", "arguments": {"path": "."}}]\n```\n'

        provider = _LoopingProvider()
        bot = LocalDoremonMaster.__new__(LocalDoremonMaster)
        state = {
            "active_session": "s1",
            "model": "groq:llama-3.3-70b-versatile",
            "personality": "coding_agent",
            "work_dir": ".",
            "sessions": {"s1": {"messages": [], "attachments": []}},
        }
        bot._get_user_state = lambda _uid: state
        bot._get_stm = lambda _uid, _sid: state["sessions"]["s1"]["messages"]
        bot.get_active_personality = lambda _uid: CodingAgentPersonality()
        bot.provider_manager = MagicMock()
        bot.provider_manager.get_provider.return_value = provider
        bot.db = MagicMock()
        bot.db.recall.return_value = ""
        bot.save_session = MagicMock()
        bot.pending_approvals = {}
        bot._approval_lock = threading.Lock()
        bot._cancel_events = {}
        bot._cancel_lock = threading.Lock()

        with patch("app.core.agent.embed_or_none", return_value=None), \
             patch("app.core.agent.get_web_context"), \
             patch.object(CodingAgentPersonality, "execute_tool", return_value="(empty directory)"):
            events = [json.loads(e) for e in bot.chat_stream("local_user", "make svg maker", "s1")]

        # Must stop at 3 attempts instead of looping 10 times!
        self.assertEqual(len(provider.seen_contexts), 3)
        # Tool result fed back using role="user" (NOT mid-conversation role="system")
        self.assertEqual(provider.seen_contexts[1][-1]["role"], "user")
        self.assertIn("[TOOL RESULT", provider.seen_contexts[1][-1]["content"])
        # No raw ```tool_call JSON leaked in streamed tokens
        all_tokens = "".join(e.get("token", "") for e in events)
        self.assertNotIn("```tool_call", all_tokens)
        self.assertIn("repeated identical tool call", all_tokens.lower())


if __name__ == "__main__":
    unittest.main()
