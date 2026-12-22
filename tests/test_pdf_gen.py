import os
import shutil
import tempfile
import threading
import unittest
from unittest.mock import MagicMock

import pymupdf
from fastapi.testclient import TestClient

from app.core.agent import LocalDoremonMaster
from app.personalities.standard import StandardChatbotPersonality
from app.services.pdf_gen_service import generate_pdf, markdown_to_html


class TestPdfGenerationTool(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="doremon_pdfgen_")

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_markdown_to_html_formats_and_escapes(self):
        md = (
            "## Summary\n\n"
            "This is **bold**, *italic*, and `code` with <script>alert(1)</script>.\n\n"
            "- Item one\n"
            "- Item two\n\n"
            "| Name | Score |\n"
            "| --- | --- |\n"
            "| Alice | 95 |\n\n"
            "```python\nprint('hi')\n```\n"
        )
        html = markdown_to_html(md, title="Report <Q4>")
        self.assertIn("<h1>Report &lt;Q4&gt;</h1>", html)
        self.assertIn("<h2>Summary</h2>", html)
        self.assertIn("<b>bold</b>", html)
        self.assertIn("<i>italic</i>", html)
        self.assertIn("<code>code</code>", html)
        self.assertNotIn("<script>", html)
        self.assertIn("<ul>", html)
        self.assertIn("<table>", html)
        self.assertIn("<pre>print", html)

    def test_generate_pdf_creates_paginated_readable_pdf(self):
        long_body = "\n\n".join(
            f"## Section {i}\n\nParagraph {i} contains detailed notes about architecture, security, and testing. " * 3
            for i in range(1, 18)
        )
        msg, fname = generate_pdf("Engineering Spec", long_body, filename="spec_v1", output_dir=self.tmpdir)
        self.assertIsNotNone(fname)
        self.assertEqual(fname, "spec_v1.pdf")
        self.assertIn("Saved PDF", msg)

        full_path = os.path.join(self.tmpdir, fname)
        self.assertTrue(os.path.isfile(full_path))

        doc = pymupdf.open(full_path)
        self.assertGreaterEqual(len(doc), 2)
        first_text = doc[0].get_text()
        self.assertIn("Engineering Spec", first_text)
        self.assertIn("Page 1 of", first_text)
        doc.close()

    def test_generate_pdf_rejects_empty_input(self):
        msg, fname = generate_pdf("", "   ", output_dir=self.tmpdir)
        self.assertIsNone(fname)
        self.assertIn("[ERROR]", msg)

    def test_standard_mode_generate_pdf_tool_emits_event(self):
        bot = LocalDoremonMaster.__new__(LocalDoremonMaster)
        state = {"active_session": "s1", "model": "x", "work_dir": "", "sessions": {"s1": {"messages": [], "attachments": []}}}
        bot.get_active_personality = lambda _uid: StandardChatbotPersonality()
        bot.create_pdf = MagicMock(return_value=("📄 Saved PDF 'doc_1.pdf'", "doc_1.pdf"))
        bot.pending_approvals = {}
        bot._approval_lock = threading.Lock()
        bot._cancel_events = {}
        bot._cancel_lock = threading.Lock()

        events = list(
            bot._handle_tool_calls(
                '```tool_call\n{"name": "generate_pdf", "arguments": {"title": "Notes", "content": "Hello"}}\n```',
                state,
                "local_user",
                "s1",
            )
        )
        pdf_ev = next(e for e in events if isinstance(e, dict) and e.get("type") == "pdf")
        self.assertEqual(pdf_ev, {"type": "pdf", "filename": "doc_1.pdf", "title": "Notes", "url": "/pdfs/doc_1.pdf"})

    def test_pdf_routes_and_path_guards(self):
        import app.main as main_mod
        client = TestClient(main_mod.app)
        self.assertEqual(client.get("/pdfs/..%5Csecret.pdf").status_code, 400)
        self.assertEqual(client.get("/pdfs/.secret_key").status_code, 400)
        self.assertEqual(client.get("/pdfs/missing.pdf").status_code, 404)


if __name__ == "__main__":
    unittest.main()
