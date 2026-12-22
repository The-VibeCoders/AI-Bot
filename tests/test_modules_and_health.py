import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.modules import ALL_MODULES, parse_enabled_modules


class TestModulesHealthAndCache(unittest.TestCase):
    def test_parse_enabled_modules(self):
        self.assertEqual(parse_enabled_modules(""), frozenset(ALL_MODULES))
        self.assertEqual(parse_enabled_modules("all"), frozenset(ALL_MODULES))
        # 'chat' is always enabled even when omitted
        self.assertEqual(parse_enabled_modules("rag,pdf_gen"), frozenset({"chat", "rag", "pdf_gen"}))
        self.assertEqual(parse_enabled_modules("chat,unknown"), frozenset({"chat"}))

    def test_health_and_no_store_and_module_gating(self):
        import app.main as main_mod
        client = TestClient(main_mod.app)

        root = client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertEqual(root.headers.get("cache-control"), "no-store")

        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        body = h.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("chat", body["enabled_modules"])
        self.assertIn("configured_providers", body)

        with patch.dict(os.environ, {"DOREMON_ENABLED_MODULES": "chat"}):
            self.assertEqual(client.post("/draw", json={"prompt": "cat"}).status_code, 403)
            self.assertEqual(client.post("/pdf/generate", json={"title": "t", "content": "c"}).status_code, 403)
            self.assertEqual(client.get("/memory/stats").status_code, 403)
            self.assertEqual(client.get("/work-dir").status_code, 403)

    def test_chat_only_boot_does_not_import_torch_or_chromadb(self):
        env = dict(os.environ)
        env["DOREMON_ENABLED_MODULES"] = "chat"
        code = (
            "import sys, app.main; "
            "assert 'torch' not in sys.modules, 'torch should not load in chat-only mode'; "
            "assert 'diffusers' not in sys.modules, 'diffusers should not load in chat-only mode'; "
            "assert 'chromadb' not in sys.modules, 'chromadb should not load in chat-only mode'; "
            "print('OK')"
        )
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        self.assertIn("OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
