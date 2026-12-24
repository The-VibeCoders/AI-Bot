import io
import os
import tempfile
import unittest
import zipfile
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.project_map import build_project_map, invalidate_project_map
from app.core.providers.base import RATE_LIMIT
from app.core.providers.model_router import ModelRouter
from app.core.sandbox import build_safe_sandbox_env, check_sandbox_command
from app.personalities.coding_agent import CodingAgentPersonality


class TestSandboxIsolationAndSecurity(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._sandbox_dir = os.path.join(self._tmp.name, "sandbox")
        self._uploads_dir = os.path.join(self._tmp.name, "uploads")
        self._pdfs_dir = os.path.join(self._tmp.name, "pdfs")
        os.makedirs(self._sandbox_dir, exist_ok=True)
        os.makedirs(self._uploads_dir, exist_ok=True)
        os.makedirs(self._pdfs_dir, exist_ok=True)

        self._env_patch = patch.dict(os.environ, {"DOREMON_SANDBOX_MODE": "true"}, clear=False)
        self._env_patch.start()
        self._dir_patches = [
            patch("app.core.sandbox.SANDBOX_DIR", self._sandbox_dir),
            patch("app.core.sandbox.UPLOADS_DIR", self._uploads_dir),
            patch("app.core.sandbox.PDFS_DIR", self._pdfs_dir),
        ]
        for p in self._dir_patches:
            p.start()

        self.client = TestClient(main_mod.app)
        self.hdr_a = {"X-Client-ID": "visitor_aaaa1111"}
        self.hdr_b = {"X-Client-ID": "visitor_bbbb2222"}

    def tearDown(self):
        for p in self._dir_patches:
            p.stop()
        self._env_patch.stop()
        main_mod.bot.users_state.pop("sbx_visitor_aaaa1111", None)
        main_mod.bot.users_state.pop("sbx_visitor_bbbb2222", None)
        self._tmp.cleanup()

    def test_cross_visitor_sandbox_files_and_zip(self):
        r = self.client.put(
            "/sandbox/file",
            json={"path": "index.html", "content": "<h1>Alice Sandbox</h1>"},
            headers=self.hdr_a,
        )
        self.assertEqual(r.status_code, 200)

        r_b = self.client.put(
            "/sandbox/file",
            json={"path": "secret.txt", "content": "Bob only"},
            headers=self.hdr_b,
        )
        self.assertEqual(r_b.status_code, 200)

        files_a = [f["path"] for f in self.client.get("/sandbox/files", headers=self.hdr_a).json()["files"]]
        files_b = [f["path"] for f in self.client.get("/sandbox/files", headers=self.hdr_b).json()["files"]]
        self.assertEqual(files_a, ["index.html"])
        self.assertEqual(files_b, ["secret.txt"])

        self.assertEqual(self.client.get("/sandbox/file?path=secret.txt", headers=self.hdr_a).status_code, 404)
        self.assertEqual(self.client.get("/sandbox/file?path=../sbx_visitor_bbbb2222/secret.txt", headers=self.hdr_a).status_code, 400)

        zip_resp = self.client.get("/sandbox/export?name=my-app", headers=self.hdr_a)
        self.assertEqual(zip_resp.status_code, 200)
        self.assertIn("application/zip", zip_resp.headers.get("content-type", ""))
        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
            self.assertEqual(zf.namelist(), ["my-app/index.html"])
            self.assertIn(b"Alice Sandbox", zf.read("my-app/index.html"))

        del_r = self.client.delete("/sandbox/file?path=index.html", headers=self.hdr_a)
        self.assertEqual(del_r.status_code, 200)
        self.assertEqual(self.client.get("/sandbox/files", headers=self.hdr_a).json()["files"], [])

    def test_sandbox_directories_rename_scaffold_and_zip(self):
        mk = self.client.post("/sandbox/mkdir", json={"path": "src/components"}, headers=self.hdr_a)
        self.assertEqual(mk.status_code, 200)
        listing = self.client.get("/sandbox/files", headers=self.hdr_a).json()
        self.assertIn("src", listing["dirs"])
        self.assertIn("src/components", listing["dirs"])

        # Traversal blocked on mkdir / rename / delete_dir
        self.assertEqual(self.client.post("/sandbox/mkdir", json={"path": "../evil"}, headers=self.hdr_a).status_code, 400)
        self.assertEqual(self.client.post("/sandbox/rename", json={"old_path": "src", "new_path": "../evil"}, headers=self.hdr_a).status_code, 400)
        self.assertEqual(self.client.delete("/sandbox/dir?path=..", headers=self.hdr_a).status_code, 400)

        ren = self.client.post("/sandbox/rename", json={"old_path": "src/components", "new_path": "src/ui"}, headers=self.hdr_a)
        self.assertEqual(ren.status_code, 200)
        self.assertIn("src/ui", self.client.get("/sandbox/files", headers=self.hdr_a).json()["dirs"])

        sc = self.client.post("/sandbox/scaffold", json={"template": "web"}, headers=self.hdr_a)
        self.assertEqual(sc.status_code, 200)
        self.assertIn("index.html", sc.json()["created"])

        zip_resp = self.client.get("/sandbox/export?name=demo-web", headers=self.hdr_a)
        self.assertEqual(zip_resp.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
            names = zf.namelist()
            self.assertIn("demo-web/index.html", names)
            self.assertIn("demo-web/src/styles.css", names)
            self.assertIn("demo-web/src/app.js", names)
            self.assertIn("demo-web/src/ui/", names)
            self.assertIn("demo-web/assets/", names)

        dd = self.client.delete("/sandbox/dir?path=src/ui", headers=self.hdr_a)
        self.assertEqual(dd.status_code, 200)
        self.assertNotIn("src/ui", self.client.get("/sandbox/files", headers=self.hdr_a).json()["dirs"])

    def test_cross_visitor_sessions_and_pdf_isolation(self):
        sa = self.client.post("/sessions/new", headers=self.hdr_a).json()["id"]
        sb = self.client.post("/sessions/new", headers=self.hdr_b).json()["id"]
        self.assertNotEqual(sa, sb)

        fa = self.client.post("/memory/facts", json={"content": "Alice unique test fact"}, headers=self.hdr_a)
        self.assertEqual(fa.status_code, 200)
        fid = fa.json()["fact"]["id"]
        try:
            facts_b = self.client.get("/memory/facts", headers=self.hdr_b).json()["facts"]
            self.assertFalse(any(f["id"] == fid for f in facts_b))
        finally:
            self.client.delete(f"/memory/facts/{fid}", headers=self.hdr_a)

        pdf_a = self.client.post(
            "/pdf/generate",
            json={"title": "Alice Doc", "content": "Private content", "filename": "alice_only.pdf"},
            headers=self.hdr_a,
        )
        self.assertEqual(pdf_a.status_code, 200)
        self.assertTrue(pdf_a.json()["success"])
        self.assertEqual(self.client.get("/pdfs/alice_only.pdf", headers=self.hdr_a).status_code, 200)
        self.assertEqual(self.client.get("/pdfs/alice_only.pdf", headers=self.hdr_b).status_code, 404)

    def test_set_work_dir_locked_in_sandbox_mode(self):
        r = self.client.post("/work-dir/set", json={"path": "/etc"}, headers=self.hdr_a)
        self.assertEqual(r.status_code, 200)
        self.assertIn("[ERROR]", r.json()["message"])

        wd = self.client.get("/work-dir", headers=self.hdr_a).json()
        self.assertTrue(wd["sandbox_mode"])
        self.assertIn("sbx_visitor_aaaa1111", wd["work_dir"])

    def test_shell_sandbox_blocks_dangerous_commands_and_strips_secrets(self):
        for bad in ("curl https://example.com", "env", "printenv", "cat ../secret.txt", "cat /etc/passwd"):
            self.assertIsNotNone(check_sandbox_command(bad), f"Expected blocked: {bad}")

        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_super_secret", "DOREMON_SECRET_KEY": "topsecret"}):
            env = build_safe_sandbox_env(self._sandbox_dir)
            self.assertNotIn("GROQ_API_KEY", env)
            self.assertNotIn("DOREMON_SECRET_KEY", env)

        agent = CodingAgentPersonality()
        res = agent._execute_shell("env", self._sandbox_dir)
        self.assertIn("[ERROR]", res)

        ok_res = agent._execute_shell("python3 -c \"print('sandbox_ok')\"", self._sandbox_dir)
        self.assertIn("sandbox_ok", ok_res)

    def test_ephemeral_byok_header_never_persisted(self):
        fake_provider = MagicMock()
        fake_provider.model_id = "test-model"
        fake_provider.supports_native_tools = False
        fake_provider.supports_vision = False
        fake_provider.supports_native_pdf = False
        fake_provider.chat_stream.return_value = iter(["Hello from personal key"])

        with patch.object(main_mod.bot.provider_manager, "build_ephemeral_provider", return_value=fake_provider) as mock_build, \
             patch("app.core.providers.key_store.save_provider") as mock_save_p, \
             patch("app.core.providers.key_store.save_key") as mock_save_k:
            resp = self.client.get(
                "/chat?message=hi",
                headers={
                    **self.hdr_a,
                    "X-User-API-Key": "sk-user-ephemeral-123",
                    "X-User-Provider": "openai_compatible",
                    "X-User-Base-URL": "https://api.groq.com/openai/v1",
                    "X-User-Model": "llama-3.1-8b-instant",
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn("Hello from personal key", resp.text)
            mock_build.assert_called_once()
            mock_save_p.assert_not_called()
            mock_save_k.assert_not_called()

    def test_playground_html_and_sandboxed_iframe(self):
        r = self.client.get("/playground")
        self.assertEqual(r.status_code, 200)
        self.assertIn('sandbox="allow-scripts"', r.text)
        self.assertNotIn("allow-same-origin", r.text)
        self.assertIn("/static/playground.js", r.text)

    def test_project_map_cache_and_invalidation(self):
        ws = os.path.join(self._sandbox_dir, "proj_cache")
        os.makedirs(ws, exist_ok=True)
        fp = os.path.join(ws, "hello.py")
        with open(fp, "w", encoding="utf-8") as f:
            f.write("def alpha():\n    return 1\n")

        m1 = build_project_map(ws)
        self.assertIn("hello.py", m1)
        m2 = build_project_map(ws)
        self.assertEqual(m1, m2)

        fp2 = os.path.join(ws, "second.py")
        with open(fp2, "w", encoding="utf-8") as f:
            f.write("def beta():\n    return 2\n")
        invalidate_project_map(ws)
        m3 = build_project_map(ws)
        self.assertIn("second.py", m3)

    def test_key_store_env_fallback_when_stored_key_empty(self):
        from app.core.providers import key_store
        fake_store = {"providers": {"groq": {"type": "openai_compatible", "api_key": "", "base_url": "https://api.groq.com/openai/v1", "models": []}}, "model_map": {}}
        with patch.object(key_store, "_load", return_value=fake_store), \
             patch.dict(os.environ, {"GROQ_API_KEY": "gsk_env_test", "GROQ_MODELS": "llama-3.1-8b-instant"}, clear=False):
            models = key_store.list_cloud_models()
            self.assertIn({"model": "llama-3.1-8b-instant", "provider": "groq"}, models)


class TestModelRouterUpgrades(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._now_val = 1000.0
        self.router = ModelRouter(
            db_path=os.path.join(self._tmp.name, "router.db"),
            time_fn=lambda: self._now_val,
        )

    def tearDown(self):
        self.router.close()
        self._tmp.cleanup()

    def test_latency_and_task_scoring(self):
        pm = MagicMock()

        def fake_provider(mid):
            p = MagicMock()
            p.supports_native_tools = "coder" in mid
            p.supports_native_pdf = "gemini" in mid
            p.supports_vision = "gemini" in mid
            return p

        pm.get_provider.side_effect = fake_provider
        cands = ["fast:chat", "slow:chat", "groq:coder-model", "google:gemini-flash"]

        self.router.record_success("fast:chat", prompt_tokens=100, completion_tokens=50, latency_ms=250)
        self.router.record_success("slow:chat", prompt_tokens=100, completion_tokens=50, latency_ms=7000)

        chat_best = self.router.select_best(cands, task_type="chat", provider_manager=pm)
        self.assertEqual(chat_best["model_id"], "fast:chat")

        coding_best = self.router.select_best(cands, task_type="coding", provider_manager=pm)
        self.assertEqual(coding_best["model_id"], "groq:coder-model")

        pdf_best = self.router.select_best(cands, task_type="pdf", provider_manager=pm)
        self.assertEqual(pdf_best["model_id"], "google:gemini-flash")

        vision_best = self.router.select_best(cands, task_type="vision", provider_manager=pm)
        self.assertEqual(vision_best["model_id"], "google:gemini-flash")

    def test_exponential_cooldown_backoff_resets_on_success(self):
        self.router.record_failure("m:1", RATE_LIMIT, "rate limited")
        cd1 = self.router.get_model_status("m:1")["cooldown_seconds"]
        self.router.record_failure("m:1", RATE_LIMIT, "rate limited again")
        cd2 = self.router.get_model_status("m:1")["cooldown_seconds"]
        self.assertGreater(cd2, cd1)

        self.router.record_success("m:1", prompt_tokens=10, completion_tokens=10, latency_ms=200)
        self.assertEqual(self.router._state["m:1"]["error_streak"], 0)

    def test_models_status_exposes_recommended_by_task(self):
        client = TestClient(main_mod.app)
        # Stub a model: CI has no provider keys or Ollama, so none would be listed.
        with patch.object(main_mod.bot, "get_model_statuses", return_value=[{"model_id": "fake-model"}]):
            r = client.get("/models/status")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("recommended_by_task", data)
        for key in ("chat", "coding", "pdf", "vision"):
            self.assertIn(key, data["recommended_by_task"])


if __name__ == "__main__":
    unittest.main()
