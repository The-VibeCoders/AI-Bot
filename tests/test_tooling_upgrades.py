import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from app.core.agent import LocalDoremonMaster
from app.personalities.coding_agent import CodingAgentPersonality
from app.personalities.standard import StandardChatbotPersonality
from app.services.scraper_service import _is_safe_url, fetch_page_text
from app.utils.search_intent import should_auto_search


class _MockProvider:
    def __init__(self, *, vision=False, native_pdf=False):
        self.supports_vision = vision
        self.supports_native_pdf = native_pdf
        self.calls = []

    def chat_stream(self, messages, stream=True, media=None):
        self.calls.append({"messages": messages, "media": media})
        yield "ok"


def _stub_bot(personality=None, provider=None, attachments=None):
    bot = LocalDoremonMaster.__new__(LocalDoremonMaster)
    state = {
        "active_session": "s1",
        "model": "groq:llama-3.3-70b-versatile",
        "personality": getattr(personality, "id", "standard"),
        "work_dir": "",
        "sessions": {"s1": {"messages": [{"role": "user", "content": "prev"}], "attachments": attachments or []}},
    }
    bot.users_state = {"local_user": state}
    bot._get_user_state = lambda _uid: state
    bot._get_stm = lambda _uid, _sid: state["sessions"]["s1"]["messages"]
    bot.get_active_personality = lambda _uid: personality or StandardChatbotPersonality()
    bot.provider_manager = MagicMock()
    bot.provider_manager.get_provider.return_value = provider or _MockProvider()
    bot.provider_manager.list_cloud_models.return_value = []
    bot._get_vision_capable_models = lambda limit=5: ["gemini:gemini-2.5-flash"]
    bot.db = MagicMock()
    bot.db.recall.return_value = ""
    bot.db.recall_by_session.return_value = ""
    bot.save_session = MagicMock()
    bot.pending_approvals = {}
    bot._approval_lock = threading.Lock()
    bot._cancel_events = {}
    bot._cancel_lock = threading.Lock()
    bot._model_cache = ["old-model"]
    bot._model_cache_time = 9999999999.0
    bot._model_cache_ttl = 30
    return bot, state


class TestToolingUpgrades(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="doremon_tool_test_")
        self.uploads = os.path.join(self.tmpdir, "uploads")
        os.makedirs(self.uploads, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # ── 1. Non-PDF uploads ──────────────────────────────────────────
    def test_text_file_read_directly_without_ollama(self):
        path = os.path.join(self.uploads, "1111aaaa_notes.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write("def answer():\n    return 42\n")
        provider = _MockProvider(vision=False)
        bot, _ = _stub_bot(provider=provider, attachments=[
            {"filename": "1111aaaa_notes.py", "displayName": "notes.py", "type": "text"}
        ])
        with patch("app.core.agent.BASE_DIR", self.tmpdir), \
             patch("app.core.agent.embed_or_none", return_value=None), \
             patch("app.core.agent.get_web_context") as web_mock:
            list(bot.chat_stream("local_user", "explain this code", "s1"))
        web_mock.assert_not_called()
        self.assertIn("return 42", provider.calls[0]["messages"][0]["content"])

    def test_image_attachment_sent_to_vision_and_blocked_on_text_only(self):
        img_path = os.path.join(self.uploads, "2222bbbb_pic.png")
        with open(img_path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
        att = [{"filename": "2222bbbb_pic.png", "displayName": "pic.png", "type": "image"}]

        vis_provider = _MockProvider(vision=True)
        bot_vis, _ = _stub_bot(provider=vis_provider, attachments=att)
        with patch("app.core.agent.BASE_DIR", self.tmpdir), \
             patch("app.core.agent.embed_or_none", return_value=None):
            list(bot_vis.chat_stream("local_user", "what is in this image", "s1"))
        self.assertEqual(vis_provider.calls[0]["media"][0]["mime_type"], "image/png")

        txt_provider = _MockProvider(vision=False)
        bot_txt, _ = _stub_bot(provider=txt_provider, attachments=att)
        with patch("app.core.agent.BASE_DIR", self.tmpdir):
            events = [json.loads(e) for e in bot_txt.chat_stream("local_user", "what is in this image", "s1")]
        self.assertEqual(txt_provider.calls, [])
        self.assertIn("gemini:gemini-2.5-flash", events[0]["token"])

    # ── 2. Model cache & safe switch_model ──────────────────────────
    def test_switch_model_preserves_history_and_cache_invalidates(self):
        bot, state = _stub_bot()
        bot.switch_model("local_user", "openai:gpt-4o")
        self.assertEqual(state["model"], "openai:gpt-4o")
        self.assertEqual(len(state["sessions"]["s1"]["messages"]), 1)
        bot.invalidate_model_cache()
        self.assertIsNone(bot._model_cache)
        self.assertEqual(bot._model_cache_time, 0)

    # ── 3. SSRF protection & smart web search ───────────────────────
    def test_ssrf_url_blocking_and_smart_search(self):
        for bad in (
            "file:///etc/passwd",
            "http://127.0.0.1:8000/",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://192.168.1.5/",
        ):
            with self.subTest(url=bad):
                self.assertFalse(_is_safe_url(bad))
                self.assertIn("blocked", fetch_page_text(bad).lower())

        self.assertFalse(should_auto_search("hi"))
        self.assertFalse(should_auto_search("explain recursion in python"))
        self.assertFalse(should_auto_search("fix this function"))
        self.assertTrue(should_auto_search("latest AI news today"))
        self.assertTrue(should_auto_search("search the web for FastAPI docs"))
        self.assertTrue(should_auto_search("what is the weather in Tokyo"))

    # ── 4. Robust tool-call parser ──────────────────────────────────
    def test_parse_json_tool_call_and_legacy_escaped_parens(self):
        bot, _ = _stub_bot()
        text_json = (
            "Let me write that file.\n"
            "```tool_call\n"
            '{"name": "write_file", "arguments": {"filepath": "a.py", "content": "def f(x):\\n    return (x + 1)\\n"}}\n'
            "```"
        )
        calls = bot._parse_tool_calls(text_json)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "write_file")
        self.assertEqual(calls[0]["args"]["content"], "def f(x):\n    return (x + 1)\n")

        legacy = '[[TOOL_CALL: write_file(filepath="a.py", content="print(\\"hi (there)\\")\\n")]]'
        legacy_calls = bot._parse_tool_calls(legacy)
        self.assertEqual(len(legacy_calls), 1)
        self.assertEqual(legacy_calls[0]["args"]["content"], 'print("hi (there)")\n')

    # ── 5. Coding Agent new tools & git_undo approval ───────────────
    def test_coding_agent_search_line_range_and_git_undo_approval(self):
        ca = CodingAgentPersonality()
        with open(os.path.join(self.tmpdir, "app.py"), "w", encoding="utf-8") as f:
            f.write("line1\nneedle_value = 7\nline3\nline4\n")
        os.makedirs(os.path.join(self.tmpdir, "node_modules"), exist_ok=True)
        with open(os.path.join(self.tmpdir, "node_modules", "skip.py"), "w", encoding="utf-8") as f:
            f.write("needle_value = ignored\n")

        found = ca.execute_tool("find_files", {"pattern": "*.py"}, self.tmpdir)
        self.assertIn("app.py", found)
        self.assertNotIn("skip.py", found)

        grepped = ca.execute_tool("grep_search", {"query": "needle_value"}, self.tmpdir)
        self.assertIn("app.py:2:", grepped)
        self.assertNotIn("skip.py", grepped)

        ranged = ca.execute_tool("read_file", {"filepath": "app.py", "start_line": 2, "end_line": 3}, self.tmpdir)
        self.assertIn("2: needle_value = 7", ranged)
        self.assertNotIn("line1", ranged)

        self.assertIn("git_undo", ca.requires_approval)
        bot, state = _stub_bot(personality=ca)
        state["work_dir"] = self.tmpdir
        bot.git_undo = MagicMock(return_value="[SUCCESS] undone")

        gen = bot._handle_tool_calls('```tool_call\n{"name": "git_undo", "arguments": {}}\n```', state, "local_user", "s1")
        req = next(gen)
        self.assertEqual(req["type"], "approval")
        self.assertEqual(req["tool"], "git_undo")
        bot.approve_tool(req["req_id"], False)
        list(gen)
        bot.git_undo.assert_not_called()

    # ── 6. Standard mode tools ──────────────────────────────────────
    def test_standard_mode_tools_execute(self):
        std = StandardChatbotPersonality()
        self.assertEqual(
            {t["function"]["name"] for t in std.tools},
            {"web_search", "fetch_url", "generate_image", "generate_pdf"},
        )
        bot, state = _stub_bot(personality=std)
        bot.draw = MagicMock(return_value=("Saved!", "gen_tool.png"))

        with patch("app.core.agent.get_web_context", return_value="Search result"), \
             patch("app.core.agent.fetch_page_text", return_value="Page body"):
            res = list(bot._handle_tool_calls(
                '```tool_call\n[\n'
                '  {"name": "web_search", "arguments": {"query": "python"}},\n'
                '  {"name": "fetch_url", "arguments": {"url": "https://example.com"}},\n'
                '  {"name": "generate_image", "arguments": {"prompt": "a cat"}}\n'
                ']\n```',
                state,
                "local_user",
                "s1",
            ))
        img_events = [e for e in res if isinstance(e, dict) and e.get("type") == "image"]
        follow_ups = [e for e in res if isinstance(e, str)]
        self.assertEqual(img_events, [{"type": "image", "filename": "gen_tool.png", "prompt": "a cat"}])
        self.assertIn("Search result", follow_ups[0])
        self.assertIn("Page body", follow_ups[0])
        self.assertIn("Saved!", follow_ups[0])


if __name__ == "__main__":
    unittest.main()
