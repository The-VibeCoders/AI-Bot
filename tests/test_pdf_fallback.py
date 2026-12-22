import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf

from app.core.agent import LocalDoremonMaster
from app.core.database import ChromaMemoryDB
from app.core.providers.anthropic_provider import AnthropicProvider
from app.core.providers.gemini_provider import GeminiProvider
from app.core.providers.openai_provider import OpenAIProvider
from app.personalities.standard import StandardChatbotPersonality
from app.services.pdf_service import (
    extract_pdf_text,
    ingest_pdf_detailed,
    load_cached_text,
    render_pdf_pages,
    select_relevant_chunks,
)
from app.utils.compat import embed_or_none


def _create_pdf(path: str, text: str | None = None):
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


class _DummyProvider:
    def __init__(self, *, vision=False, native_pdf=False):
        self.supports_vision = vision
        self.supports_native_pdf = native_pdf
        self.calls = []

    def chat_stream(self, messages, stream=True, media=None):
        self.calls.append({"messages": messages, "media": media})
        yield "Answered from PDF."


class TestPdfFallbackPipeline(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="doremon_pdf_fb_")
        self.uploads_dir = os.path.join(self.tmpdir, "uploads")
        os.makedirs(self.uploads_dir, exist_ok=True)
        self.digital_pdf = os.path.join(self.uploads_dir, "abcd1234_resume.pdf")
        self.scanned_pdf = os.path.join(self.uploads_dir, "efgh5678_scan.pdf")
        _create_pdf(
            self.digital_pdf,
            "Jane Doe is a senior Python backend engineer specializing in FastAPI and PostgreSQL.",
        )
        _create_pdf(self.scanned_pdf, text=None)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_extract_digital_and_scanned_pdfs(self):
        dig = extract_pdf_text(self.digital_pdf)
        self.assertEqual(dig["status"], "ok")
        self.assertEqual(dig["extractor"], "pymupdf")
        self.assertIn("Jane Doe", dig["text"])

        scn = extract_pdf_text(self.scanned_pdf)
        self.assertEqual(scn["status"], "scanned")
        self.assertEqual(scn["page_count"], 1)

        pngs = render_pdf_pages(self.scanned_pdf, max_pages=2)
        self.assertEqual(len(pngs), 1)
        self.assertTrue(pngs[0].startswith(b"\x89PNG"))

    def test_select_relevant_chunks_respects_budget(self):
        big = ("Alpha intro. " * 200) + "\nSECRET_TOKEN_XYZ_999 pricing is $42.\n" + ("Omega tail. " * 200)
        picked = select_relevant_chunks(big, "What is the SECRET_TOKEN_XYZ_999 pricing?", max_chars=2500)
        self.assertIn("SECRET_TOKEN_XYZ_999", picked)
        self.assertLessEqual(len(picked), 2550)

    def test_embed_or_none_rejects_errors_and_zero_vectors(self):
        with patch("app.utils.compat.ollama.embed", side_effect=RuntimeError("offline")), \
             patch("app.utils.compat.ollama.embeddings", side_effect=RuntimeError("offline")):
            self.assertIsNone(embed_or_none("hello"))

        with patch("app.utils.compat.ollama.embed", return_value={"embeddings": [[0.0] * 4]}), \
             patch("app.utils.compat.ollama.embeddings", return_value={"embedding": [0.0] * 4}):
            self.assertIsNone(embed_or_none("hello"))

    def test_ingest_caches_text_without_zero_vectors_when_embedder_offline(self):
        db = ChromaMemoryDB.__new__(ChromaMemoryDB)
        db.collection = MagicMock()
        with patch("app.core.database._embed", return_value=None):
            res = ingest_pdf_detailed(self.digital_pdf, db, "local_user", "s1")
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["vectorized_chunks"], 0)
        db.collection.add.assert_not_called()
        cached = load_cached_text(self.digital_pdf)
        self.assertIn("Jane Doe", cached)

    def _make_bot(self, provider, attachments, vision_models=None):
        bot = LocalDoremonMaster.__new__(LocalDoremonMaster)
        state = {
            "active_session": "s1",
            "model": "groq:llama-3.3-70b-versatile",
            "personality": "standard",
            "work_dir": "",
            "sessions": {"s1": {"messages": [], "attachments": attachments}},
        }
        bot._get_user_state = lambda _uid: state
        bot._get_stm = lambda _uid, _sid: state["sessions"]["s1"]["messages"]
        bot.get_active_personality = lambda _uid: StandardChatbotPersonality()
        bot.provider_manager = MagicMock()
        bot.provider_manager.get_provider.return_value = provider
        bot.provider_manager.list_cloud_models.return_value = []
        bot._get_vision_capable_models = lambda limit=5: vision_models or []
        bot.db = MagicMock()
        bot.db.recall.return_value = ""
        bot.db.recall_by_session.return_value = ""
        bot.save_session = MagicMock()
        bot._cancel_events = {}
        bot._cancel_lock = __import__("threading").Lock()
        return bot

    def test_text_only_model_gets_cached_pdf_text_without_web_search(self):
        provider = _DummyProvider(vision=False, native_pdf=False)
        att = [{"filename": "abcd1234_resume.pdf", "displayName": "resume.pdf", "type": "pdf"}]
        bot = self._make_bot(provider, att)

        with patch("app.core.agent.BASE_DIR", self.tmpdir), \
             patch("app.core.agent.embed_or_none", return_value=None), \
             patch("app.core.agent.get_web_context") as web_mock:
            events = [json.loads(e) for e in bot.chat_stream("local_user", "summarize this", "s1")]

        web_mock.assert_not_called()
        self.assertEqual(events[0]["token"], "Answered from PDF.")
        sys_msg = provider.calls[0]["messages"][0]["content"]
        self.assertIn("Jane Doe", sys_msg)
        self.assertIn("ALREADY extracted", sys_msg)
        self.assertIsNone(provider.calls[0]["media"])

    def test_scanned_pdf_native_pdf_provider_receives_pdf_bytes(self):
        provider = _DummyProvider(vision=True, native_pdf=True)
        att = [{"filename": "efgh5678_scan.pdf", "displayName": "scan.pdf", "type": "pdf"}]
        bot = self._make_bot(provider, att)

        with patch("app.core.agent.BASE_DIR", self.tmpdir), \
             patch("app.core.agent.embed_or_none", return_value=None), \
             patch("app.core.agent.get_web_context") as web_mock:
            list(bot.chat_stream("local_user", "read this pdf", "s1"))

        web_mock.assert_not_called()
        media = provider.calls[0]["media"]
        self.assertEqual(len(media), 1)
        self.assertEqual(media[0]["mime_type"], "application/pdf")

    def test_scanned_pdf_vision_only_provider_receives_page_pngs(self):
        provider = _DummyProvider(vision=True, native_pdf=False)
        att = [{"filename": "efgh5678_scan.pdf", "displayName": "scan.pdf", "type": "pdf"}]
        bot = self._make_bot(provider, att)

        with patch("app.core.agent.BASE_DIR", self.tmpdir), \
             patch("app.core.agent.embed_or_none", return_value=None):
            list(bot.chat_stream("local_user", "read this pdf", "s1"))

        media = provider.calls[0]["media"]
        self.assertEqual(len(media), 1)
        self.assertEqual(media[0]["mime_type"], "image/png")

    def test_scanned_pdf_text_only_model_returns_clear_notice(self):
        provider = _DummyProvider(vision=False, native_pdf=False)
        att = [{"filename": "efgh5678_scan.pdf", "displayName": "scan.pdf", "type": "pdf"}]
        bot = self._make_bot(provider, att, vision_models=["gemini:gemini-2.5-flash"])

        with patch("app.core.agent.BASE_DIR", self.tmpdir), \
             patch("app.core.agent.get_web_context") as web_mock:
            events = [json.loads(e) for e in bot.chat_stream("local_user", "read this pdf", "s1")]

        web_mock.assert_not_called()
        self.assertEqual(provider.calls, [])
        self.assertIn("scanned", events[0]["token"].lower())
        self.assertIn("gemini:gemini-2.5-flash", events[0]["token"])

    def test_multimodal_providers_format_media_payloads(self):
        sample_media = [{"mime_type": "application/pdf", "data": b"%PDF", "filename": "doc.pdf"}]
        sample_png = [{"mime_type": "image/png", "data": b"\x89PNG", "filename": "p1.png"}]

        # Gemini
        gem_client = MagicMock()
        gem_client.models.generate_content_stream.return_value = iter([SimpleNamespace(text="ok")])
        with patch("app.core.providers.gemini_provider.genai.Client", return_value=gem_client):
            list(GeminiProvider("gemini-2.5-flash", api_key="k").chat_stream([{"role": "user", "content": "read"}], media=sample_media))
        contents = gem_client.models.generate_content_stream.call_args.kwargs["contents"]
        self.assertEqual(len(contents), 2)

        # Anthropic
        ant_client = MagicMock()
        ant_client.messages.create.return_value = iter([])
        with patch("app.core.providers.anthropic_provider.Anthropic", return_value=ant_client):
            list(AnthropicProvider("claude-sonnet-4-20250514", api_key="k").chat_stream([{"role": "user", "content": "read"}], media=sample_media))
        sent = ant_client.messages.create.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(sent[0]["type"], "document")

        # OpenAI (vision PNGs)
        oai_client = MagicMock()
        oai_client.chat.completions.create.return_value = iter([])
        with patch("app.core.providers.openai_provider.OpenAI", return_value=oai_client):
            list(OpenAIProvider("gpt-4o", api_key="k").chat_stream([{"role": "user", "content": "read"}], media=sample_png))
        oai_content = oai_client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(oai_content[1]["type"], "image_url")


if __name__ == "__main__":
    unittest.main()
