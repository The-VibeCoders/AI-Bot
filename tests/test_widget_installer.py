import os
import tempfile
import unittest

import app.cli_entry as cli_entry
from app.core.widget_installer import build_snippet, inject_widget_into_site


class TestWidgetInstallerAndQuickBot(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_build_snippets_and_validation(self):
        html_snip = build_snippet("https://bot.example.com/", "pk_live_abc12345", "html")
        self.assertIn("https://bot.example.com/static/widget.js", html_snip)
        self.assertIn('data-key="pk_live_abc12345"', html_snip)
        self.assertIn("next/script", build_snippet("https://bot.example.com", "pk_live_abc12345", "nextjs"))
        self.assertIn("createElement", build_snippet("https://bot.example.com", "pk_live_abc12345", "gtm"))

        with self.assertRaises(ValueError):
            build_snippet("javascript:alert(1)", "pk_live_abc12345")
        with self.assertRaises(ValueError):
            build_snippet("https://bot.example.com", "bad key!")

    def test_inject_html_idempotent_and_dry_run(self):
        idx = os.path.join(self._tmp.name, "index.html")
        with open(idx, "w", encoding="utf-8") as f:
            f.write("<html><body><h1>Hello</h1></body></html>")

        dry = inject_widget_into_site(self._tmp.name, "https://bot.example.com", "pk_live_test1234", dry_run=True)
        self.assertTrue(dry["changed"])
        with open(idx, encoding="utf-8") as f:
            self.assertNotIn("widget.js", f.read())

        first = inject_widget_into_site(self._tmp.name, "https://bot.example.com", "pk_live_test1234")
        self.assertTrue(first["changed"])
        with open(idx, encoding="utf-8") as f:
            out = f.read()
        self.assertIn("/static/widget.js", out)
        self.assertLess(out.index("/static/widget.js"), out.index("</body>"))

        second = inject_widget_into_site(self._tmp.name, "https://bot.example.com", "pk_live_test1234")
        self.assertFalse(second["changed"])
        self.assertTrue(second["already_installed"])

    def test_inject_nextjs_layout(self):
        app_dir = os.path.join(self._tmp.name, "app")
        os.makedirs(app_dir, exist_ok=True)
        layout = os.path.join(app_dir, "layout.tsx")
        with open(layout, "w", encoding="utf-8") as f:
            f.write("export default function Root({ children }) { return <html><body>{children}</body></html>; }")

        res = inject_widget_into_site(self._tmp.name, "https://bot.example.com", "pk_live_next9999")
        self.assertTrue(res["changed"])
        with open(layout, encoding="utf-8") as f:
            content = f.read()
        self.assertIn("defer />", content)

    def test_cli_quick_bot_skip_crawl_and_inject(self):
        site_dir = os.path.join(self._tmp.name, "site")
        os.makedirs(site_dir, exist_ok=True)
        with open(os.path.join(site_dir, "index.html"), "w", encoding="utf-8") as f:
            f.write("<html><body>Site</body></html>")

        db_path = os.path.join(self._tmp.name, "qb.db")
        rc = cli_entry.main([
            "server", "quick-bot",
            "--url", "https://demo.example.com",
            "--name", "Demo Site",
            "--server", "https://bot.example.com",
            "--db-path", db_path,
            "--skip-crawl",
            "--inject", site_dir,
        ])
        self.assertEqual(rc, 0)
        with open(os.path.join(site_dir, "index.html"), encoding="utf-8") as f:
            self.assertIn("https://bot.example.com/static/widget.js", f.read())


if __name__ == "__main__":
    unittest.main()
