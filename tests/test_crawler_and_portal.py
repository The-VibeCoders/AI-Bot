import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.storage import SQLiteStore
from app.core.tenancy import RateLimiter, TenancyStore
from app.services.crawler_service import crawl_website, is_same_domain, normalize_crawl_url, path_allowed


class TestCrawlerService(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_url_normalization_domain_and_path_rules(self):
        self.assertEqual(normalize_crawl_url("https://Example.COM/pricing/#top"), "https://example.com/pricing")
        self.assertIsNone(normalize_crawl_url("https://example.com/file.pdf"))
        self.assertIsNone(normalize_crawl_url("javascript:alert(1)"))
        self.assertTrue(is_same_domain("https://www.example.com/docs", "example.com"))
        self.assertFalse(is_same_domain("https://other.com/docs", "example.com"))
        self.assertTrue(path_allowed("https://example.com/docs/start", include_paths=["/docs"]))
        self.assertFalse(path_allowed("https://example.com/blog/post", include_paths=["/docs"]))
        self.assertFalse(path_allowed("https://example.com/admin/panel", exclude_paths=["/admin"]))

    def test_crawl_bfs_sitemap_robots_and_sha256_dedup(self):
        site = {
            "https://acme.test/robots.txt": "User-agent: *\nDisallow: /private\n",
            "https://acme.test/sitemap.xml": (
                "<urlset><url><loc>https://acme.test/pricing</loc></url></urlset>"
            ),
            "https://acme.test/": (
                "<html><title>Home</title><body><nav>Nav</nav><main>Welcome to Acme cloud platform.</main>"
                "<a href='/docs'>Docs</a><a href='/private/secret'>Secret</a>"
                "<a href='https://evil.test/steal'>External</a></body></html>"
            ),
            "https://acme.test/pricing": (
                "<html><title>Pricing</title><body><main>Starter plan costs $29 per month with 100k tokens.</main></body></html>"
            ),
            "https://acme.test/docs": (
                "<html><title>Docs</title><body><main>Install the widget with one script tag.</main></body></html>"
            ),
        }

        pages_dir = os.path.join(self._tmp.name, "pages")
        first = crawl_website(
            start_url="https://acme.test/",
            pages_dir=pages_dir,
            max_pages=10,
            fetch_fn=lambda u: site.get(u),
            url_safe_fn=lambda u: True,
        )
        urls = {p["url"] for p in first["pages"]}
        self.assertEqual(urls, {"https://acme.test/", "https://acme.test/pricing", "https://acme.test/docs"})
        self.assertGreaterEqual(first["pages_blocked"], 1)  # /private blocked by robots.txt

        # Second crawl skips all unchanged pages via SHA-256 hash
        existing_hashes = {p["url"]: p["content_hash"] for p in first["pages"]}
        second = crawl_website(
            start_url="https://acme.test/",
            pages_dir=pages_dir,
            max_pages=10,
            existing_hashes=existing_hashes,
            fetch_fn=lambda u: site.get(u),
            url_safe_fn=lambda u: True,
        )
        self.assertEqual(second["pages_indexed"], 0)
        self.assertEqual(second["pages_skipped"], 3)


class TestPortalCrawlerAndWidgetCitations(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_tenancy = main_mod.tenancy
        self._orig_limiter = main_mod.rate_limiter
        self._orig_store = main_mod.bot.store
        main_mod.tenancy = TenancyStore(db_path=os.path.join(self._tmp.name, "t.db"))
        main_mod.rate_limiter = RateLimiter(default_rpm=60)
        main_mod.bot.store = SQLiteStore(db_path=os.path.join(self._tmp.name, "s.db"))
        self.client = TestClient(main_mod.app)
        self._created_dirs: list[str] = []

    def tearDown(self):
        main_mod.tenancy.close()
        main_mod.bot.store.close()
        main_mod.tenancy = self._orig_tenancy
        main_mod.rate_limiter = self._orig_limiter
        main_mod.bot.store = self._orig_store
        for d in self._created_dirs:
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
        self._tmp.cleanup()

    def test_ready_portal_and_widget_js(self):
        self.assertEqual(self.client.get("/ready").json()["status"], "ready")
        portal = self.client.get("/portal")
        self.assertEqual(portal.status_code, 200)
        self.assertIn("p-crawl-btn", portal.text)
        wjs = self.client.get("/static/widget.js")
        self.assertEqual(wjs.status_code, 200)
        self.assertIn("page_url", wjs.text)
        self.assertIn("dw-source-chip", wjs.text)

    def test_crawl_guardrails_page_awareness_citations_and_delete(self):
        tenant = main_mod.tenancy.create_tenant(
            "Site Co",
            allowed_modules=["chat", "rag"],
            allowed_origins=["https://acme.test"],
        )
        bot_info = main_mod.tenancy.create_bot(
            tenant["id"],
            "Site Bot",
            model="fake-model",
            strict_rag=True,
            fallback_message="Please email hi@acme.test",
            blocked_topics="legal advice",
            max_reply_sentences=2,
        )
        wkey = main_mod.tenancy.create_api_key(tenant["id"], key_type="widget", bot_id=bot_info["id"])
        self._created_dirs.append(main_mod._bot_docs_dir(tenant["id"], bot_info["id"]))

        # Blocks SSRF localhost URL immediately
        bad = self.client.post(
            f"/v1/bots/{bot_info['id']}/crawl",
            json={"tenant_id": tenant["id"], "start_url": "http://127.0.0.1:8000/", "sync": True},
        )
        self.assertEqual(bad.status_code, 400)

        fake_crawl_result = {
            "pages_found": 1,
            "pages_indexed": 1,
            "pages_skipped": 0,
            "pages_blocked": 0,
            "pages": [{
                "url": "https://acme.test/pricing",
                "title": "Acme Pricing",
                "filename": "page_abc123.txt",
                "content_hash": "hash1",
                "chars": 60,
                "text": "Pro plan costs $49 per month with unlimited seats.",
            }],
        }
        pages_dir = main_mod._bot_pages_dir(tenant["id"], bot_info["id"])
        os.makedirs(pages_dir, exist_ok=True)
        with open(os.path.join(pages_dir, "page_abc123.txt"), "w", encoding="utf-8") as f:
            f.write("URL: https://acme.test/pricing\nTITLE: Acme Pricing\n\nPro plan costs $49 per month with unlimited seats.")

        with patch("app.services.scraper_service._is_safe_url", return_value=True), \
             patch("app.services.crawler_service.crawl_website", return_value=fake_crawl_result), \
             patch("app.utils.compat.embed_or_none", return_value=None):
            r_crawl = self.client.post(
                f"/v1/bots/{bot_info['id']}/crawl",
                json={"tenant_id": tenant["id"], "start_url": "https://acme.test/", "sync": True},
            )
        self.assertEqual(r_crawl.status_code, 200)
        job = r_crawl.json()["job"]
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["pages_indexed"], 1)

        # Page listed
        pages = self.client.get(f"/v1/bots/{bot_info['id']}/pages?tenant_id={tenant['id']}").json()["pages"]
        self.assertEqual(len(pages), 1)
        page_id = pages[0]["id"]

        # Update bot guardrails via PATCH
        r_patch = self.client.patch(
            f"/v1/bots/{bot_info['id']}",
            json={"tenant_id": tenant["id"], "max_reply_sentences": 3},
        )
        self.assertEqual(r_patch.status_code, 200)
        self.assertEqual(r_patch.json()["bot"]["max_reply_sentences"], 3)

        # Widget chat receives page_url, guardrails, BM25 excerpt, and returns clickable source citation
        seen_msgs = []
        fake_provider = MagicMock()
        fake_provider.chat_stream.side_effect = lambda messages, stream=True: (seen_msgs.append(messages) or iter(["Pro costs $49."]))
        with patch.object(main_mod.bot.provider_manager, "get_provider", return_value=fake_provider), \
             patch("app.utils.compat.embed_or_none", return_value=None), \
             patch("app.main.is_module_enabled", return_value=True):
            r_chat = self.client.post(
                "/v1/widget/chat",
                json={
                    "message": "How much is the Pro plan?",
                    "page_url": "https://acme.test/pricing",
                    "page_title": "Acme Pricing",
                },
                headers={"X-API-Key": wkey["api_key"], "Origin": "https://acme.test"},
            )
        self.assertEqual(r_chat.status_code, 200)
        body = r_chat.json()
        self.assertTrue(any(s["url"] == "https://acme.test/pricing" for s in body["sources"]))
        sys_txt = seen_msgs[0][0]["content"]
        self.assertIn("Please email hi@acme.test", sys_txt)
        self.assertIn("legal advice", sys_txt)
        self.assertIn("at most 3 sentences", sys_txt)
        self.assertIn("CURRENT PAGE THE VISITOR IS VIEWING", sys_txt)

        # Delete crawled page
        self.assertEqual(
            self.client.delete(f"/v1/bots/{bot_info['id']}/pages/{page_id}?tenant_id={tenant['id']}").status_code,
            200,
        )
        self.assertEqual(self.client.get(f"/v1/bots/{bot_info['id']}/pages?tenant_id={tenant['id']}").json()["pages"], [])

        # Upload & delete document
        with patch("app.utils.compat.embed_or_none", return_value=None):
            r_up = self.client.post(
                f"/v1/bots/{bot_info['id']}/documents?tenant_id={tenant['id']}",
                files={"file": ("faq.txt", b"Office hours are 9am to 5pm UTC.", "text/plain")},
            )
        fname = r_up.json()["document"]["filename"]
        self.assertEqual(
            self.client.delete(f"/v1/bots/{bot_info['id']}/documents/{fname}?tenant_id={tenant['id']}").status_code,
            200,
        )
        self.assertEqual(
            self.client.get(f"/v1/bots/{bot_info['id']}/documents?tenant_id={tenant['id']}").json()["documents"],
            [],
        )


if __name__ == "__main__":
    unittest.main()
