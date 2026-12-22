import os
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.tenancy import RateLimiter, TenancyStore, hash_api_key, origin_allowed


class TestTenancyPrimitives(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "test_tenancy.db")
        self.store = TenancyStore(db_path=self.db_path)

    def tearDown(self):
        self.store.close()
        self._tmpdir.cleanup()

    def test_hashed_api_key_lifecycle(self):
        tenant = self.store.create_tenant("Acme Corp", plan="pro", allowed_modules=["chat", "rag"])
        bot = self.store.create_bot(tenant["id"], "Support Bot", model="mock-model")
        admin_key = self.store.create_api_key(tenant["id"], key_type="admin", name="cli")
        widget_key = self.store.create_api_key(tenant["id"], key_type="widget", name="site", bot_id=bot["id"])

        self.assertTrue(admin_key["api_key"].startswith("sk_live_"))
        self.assertTrue(widget_key["api_key"].startswith("pk_live_"))

        # Verify plaintext is NEVER persisted in SQLite
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute("SELECT key_hash, key_prefix FROM api_keys").fetchall()
        conn.close()
        stored_hashes = {r[0] for r in rows}
        self.assertIn(hash_api_key(admin_key["api_key"]), stored_hashes)
        self.assertIn(hash_api_key(widget_key["api_key"]), stored_hashes)
        for h, p in rows:
            self.assertNotEqual(h, admin_key["api_key"])
            self.assertNotEqual(p, admin_key["api_key"])

        resolved = self.store.resolve_api_key(widget_key["api_key"])
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["tenant_id"], tenant["id"])
        self.assertEqual(resolved["bot_id"], bot["id"])
        self.assertEqual(resolved["key_type"], "widget")

        # Revocation invalidates key
        self.assertTrue(self.store.revoke_api_key(widget_key["id"], tenant_id=tenant["id"]))
        self.assertIsNone(self.store.resolve_api_key(widget_key["api_key"]))

    def test_usage_summary(self):
        tenant = self.store.create_tenant("Beta")
        bot = self.store.create_bot(tenant["id"], "Helper")
        self.store.record_usage(tenant["id"], "chat_tokens", units=120, bot_id=bot["id"])
        self.store.record_usage(tenant["id"], "chat_tokens", units=30, bot_id=bot["id"])
        self.store.record_usage(tenant["id"], "images", units=2, bot_id=bot["id"])

        summary = self.store.get_usage_summary(tenant["id"], bot_id=bot["id"])
        self.assertEqual(summary["totals"]["chat_tokens"], 150)
        self.assertEqual(summary["totals"]["images"], 2)

    def test_rate_limiter_sliding_window(self):
        limiter = RateLimiter(default_rpm=3)
        self.assertEqual(limiter.allow("k1")[0], True)
        self.assertEqual(limiter.allow("k1")[0], True)
        self.assertEqual(limiter.allow("k1")[0], True)
        allowed, retry_after = limiter.allow("k1")
        self.assertFalse(allowed)
        self.assertGreaterEqual(retry_after, 1)
        # Independent bucket unaffected
        self.assertTrue(limiter.allow("k2")[0])

    def test_origin_allowed(self):
        self.assertTrue(origin_allowed("https://anything.example", []))
        self.assertTrue(origin_allowed("https://anything.example", ["*"]))
        self.assertTrue(origin_allowed("https://app.example.com/", ["https://app.example.com"]))
        self.assertTrue(origin_allowed("https://sub.example.com", ["example.com"]))
        self.assertTrue(origin_allowed("https://example.com", ["example.com"]))
        self.assertFalse(origin_allowed("https://evil.com", ["example.com"]))
        self.assertFalse(origin_allowed(None, ["https://example.com"]))


class TestProductionRoutes(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "routes_tenancy.db")
        self._orig_tenancy = main_mod.tenancy
        self._orig_limiter = main_mod.rate_limiter
        main_mod.tenancy = TenancyStore(db_path=self.db_path)
        main_mod.rate_limiter = RateLimiter(default_rpm=60)
        self.client = TestClient(main_mod.app)

    def tearDown(self):
        main_mod.tenancy.close()
        main_mod.tenancy = self._orig_tenancy
        main_mod.rate_limiter = self._orig_limiter
        self._tmpdir.cleanup()

    def test_tenant_isolation_and_auth_required(self):
        t_a = self.client.post("/v1/tenants", json={"name": "Tenant A"}).json()["tenant"]
        t_b = self.client.post("/v1/tenants", json={"name": "Tenant B"}).json()["tenant"]
        k_a = self.client.post(f"/v1/tenants/{t_a['id']}/keys", json={"key_type": "admin"}).json()["key"]
        k_b = self.client.post(f"/v1/tenants/{t_b['id']}/keys", json={"key_type": "admin"}).json()["key"]

        headers_a = {"X-API-Key": k_a["api_key"]}
        self.assertEqual(self.client.get(f"/v1/tenants/{t_a['id']}", headers=headers_a).status_code, 200)
        self.assertEqual(self.client.get(f"/v1/tenants/{t_b['id']}", headers=headers_a).status_code, 403)
        self.assertEqual(
            self.client.post(f"/v1/tenants/{t_b['id']}/keys", json={"key_type": "admin"}, headers=headers_a).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(f"/v1/bots?tenant_id={t_b['id']}", headers=headers_a).status_code,
            403,
        )
        # Tenant A cannot revoke Tenant B's key
        self.assertEqual(self.client.delete(f"/v1/keys/{k_b['id']}", headers=headers_a).status_code, 404)

        # When DOREMON_AUTH_REQUIRED is enabled, missing key is rejected with 401
        with patch("app.core.config.AUTH_REQUIRED", True):
            self.assertEqual(self.client.get("/v1/tenants").status_code, 401)
            self.assertEqual(self.client.get("/v1/tenants", headers=headers_a).status_code, 200)
            # Global mutating routes are also locked behind admin auth
            self.assertEqual(
                self.client.post("/providers/add", json={"name": "x", "type": "openai", "api_key": "sk-1"}).status_code,
                401,
            )
            self.assertEqual(self.client.post("/providers/remove?name=x").status_code, 401)
            self.assertEqual(self.client.post("/models/add", json={"model_id": "m", "provider": "openai"}).status_code, 401)
            self.assertEqual(self.client.post("/models/remove", json={"model_id": "m"}).status_code, 401)
            self.assertEqual(self.client.post("/models/reset-cooldown").status_code, 401)
            self.assertEqual(self.client.post("/models/budget", json={"model_id": "m", "tpm_limit": 1000}).status_code, 401)
            self.assertEqual(self.client.delete("/memory/wipe").status_code, 401)

    def test_widget_config_cors_chat_metering_and_quotas(self):
        tenant = main_mod.tenancy.create_tenant(
            "Widget Co",
            allowed_modules=["chat"],
            allowed_origins=["https://customer.example"],
            monthly_token_limit=20,
            rate_limit_rpm=2,
        )
        bot_info = main_mod.tenancy.create_bot(
            tenant["id"],
            "Sales Bot",
            greeting="Welcome!",
            primary_color="#112233",
            model="fake-model",
        )
        wkey = main_mod.tenancy.create_api_key(tenant["id"], key_type="widget", bot_id=bot_info["id"])

        # Missing or invalid key -> 401
        self.assertEqual(self.client.get("/v1/widget/config").status_code, 401)
        self.assertEqual(
            self.client.get("/v1/widget/config", headers={"X-API-Key": "pk_live_invalid"}).status_code,
            401,
        )

        # CORS preflight succeeds for widget endpoint
        preflight = self.client.options(
            "/v1/widget/chat",
            headers={
                "Origin": "https://customer.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type, x-api-key",
            },
        )
        self.assertEqual(preflight.status_code, 204)
        self.assertEqual(preflight.headers.get("access-control-allow-origin"), "https://customer.example")
        self.assertIn("X-API-Key", preflight.headers.get("access-control-allow-headers", ""))

        # Disallowed origin -> 403 without ACAO header
        bad_origin = self.client.get(
            "/v1/widget/config",
            headers={"X-API-Key": wkey["api_key"], "Origin": "https://evil.example"},
        )
        self.assertEqual(bad_origin.status_code, 403)
        self.assertIsNone(bad_origin.headers.get("access-control-allow-origin"))

        # Allowed origin -> 200 with ACAO header
        cfg = self.client.get(
            "/v1/widget/config",
            headers={"X-API-Key": wkey["api_key"], "Origin": "https://customer.example"},
        )
        self.assertEqual(cfg.status_code, 200)
        self.assertEqual(cfg.json()["name"], "Sales Bot")
        self.assertEqual(cfg.headers.get("access-control-allow-origin"), "https://customer.example")

        fake_provider = MagicMock()
        fake_provider.chat_stream.return_value = iter(["Hello ", "from widget!"])

        with patch.object(main_mod.bot.provider_manager, "get_provider", return_value=fake_provider):
            r1 = self.client.post(
                "/v1/widget/chat",
                json={"message": "Hi there"},
                headers={"X-API-Key": wkey["api_key"], "Origin": "https://customer.example"},
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["reply"], "Hello from widget!")
            self.assertEqual(r1.headers.get("access-control-allow-origin"), "https://customer.example")

            # Usage recorded
            usage = self.client.get(f"/v1/bots/{bot_info['id']}/usage?tenant_id={tenant['id']}")
            self.assertEqual(usage.status_code, 200)
            self.assertGreater(usage.json()["totals"]["chat_tokens"], 0)

            # Second request allowed (rpm=2)
            fake_provider.chat_stream.return_value = iter(["ok"])
            r2 = self.client.post(
                "/v1/widget/chat",
                json={"message": "Second"},
                headers={"X-API-Key": wkey["api_key"], "Origin": "https://customer.example"},
            )
            self.assertEqual(r2.status_code, 200)

            # Third request hits RPM rate limit -> 429
            r3 = self.client.post(
                "/v1/widget/chat",
                json={"message": "Third"},
                headers={"X-API-Key": wkey["api_key"], "Origin": "https://customer.example"},
            )
            self.assertEqual(r3.status_code, 429)
            self.assertIn("Rate limit", r3.json()["detail"])

        # Token quota enforcement -> 429
        main_mod.rate_limiter = RateLimiter(default_rpm=60)
        main_mod.tenancy.record_usage(tenant["id"], "chat_tokens", units=100, bot_id=bot_info["id"])
        r4 = self.client.post(
            "/v1/widget/chat",
            json={"message": "Over quota"},
            headers={"X-API-Key": wkey["api_key"], "Origin": "https://customer.example"},
        )
        self.assertEqual(r4.status_code, 429)
        self.assertIn("quota", r4.json()["detail"].lower())

        # Revoked widget key -> 401
        main_mod.tenancy.revoke_api_key(wkey["id"], tenant_id=tenant["id"])
        r5 = self.client.get(
            "/v1/widget/config",
            headers={"X-API-Key": wkey["api_key"], "Origin": "https://customer.example"},
        )
        self.assertEqual(r5.status_code, 401)

    def test_library_list_endpoints_and_module_gating(self):
        imgs = self.client.get("/images")
        pdfs = self.client.get("/pdfs")
        self.assertEqual(imgs.status_code, 200)
        self.assertIn("images", imgs.json())
        self.assertIsInstance(imgs.json()["images"], list)
        self.assertEqual(pdfs.status_code, 200)
        self.assertIn("pdfs", pdfs.json())
        self.assertIsInstance(pdfs.json()["pdfs"], list)

        with patch.dict(os.environ, {"DOREMON_ENABLED_MODULES": "chat"}):
            self.assertEqual(self.client.get("/images").status_code, 403)
            self.assertEqual(self.client.get("/pdfs").status_code, 403)

    def test_widget_js_and_ui_elements(self):
        wjs = self.client.get("/static/widget.js")
        self.assertEqual(wjs.status_code, 200)
        self.assertIn("doremon-widget-host", wjs.text)
        self.assertIn("safeColor", wjs.text)

        index_resp = self.client.get("/")
        self.assertEqual(index_resp.status_code, 200)
        html = index_resp.text
        script_pos = html.find("/static/App.js")
        self.assertGreater(script_pos, 0)
        for token in (
            'id="health-dot"', 'id="memory-modal"', 'id="library-modal"',
            'id="settings-modal"', 'id="pdf-gen-modal"', 'id="budget-modal"',
            'id="set-tab-bots"', 'id="bots-list"', 'id="bots-keys-list"',
            'id="bot-embed-snippet"', 'id="byok-save-btn"', 'id="byok-providers-list"',
            'id="bot-doc-file-input"', 'id="thread-search-input"',
            'id="reset-cooldowns-btn"', "App.js?v=26",
        ):
            pos = html.find(token)
            self.assertGreater(pos, -1, f"Missing {token}")
            if "-modal" in token:
                self.assertLess(pos, script_pos, f"{token} must appear before App.js script tag")

    def test_lazy_db_init_is_thread_safe(self):
        import threading
        import time
        from app.core.agent import LocalDoremonMaster

        calls = 0
        calls_lock = threading.Lock()
        sentinel = object()

        class FakeChroma:
            def __init__(self):
                nonlocal calls
                time.sleep(0.05)
                with calls_lock:
                    calls += 1
                self.collection = sentinel

        inst = LocalDoremonMaster.__new__(LocalDoremonMaster)
        inst._db = None
        inst._img_service = None
        inst._init_lock = threading.Lock()

        results = []
        with patch("app.core.agent.is_module_enabled", return_value=True), \
             patch("app.core.database.ChromaMemoryDB", FakeChroma):
            threads = [threading.Thread(target=lambda: results.append(inst.db)) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        self.assertEqual(calls, 1)
        self.assertEqual(len(results), 8)
        self.assertTrue(all(r is results[0] for r in results))

    def test_widget_multi_turn_history_and_strict_rag_isolation(self):
        tenant = main_mod.tenancy.create_tenant(
            "RAG Co",
            allowed_modules=["chat", "rag"],
            allowed_origins=["https://rag.example"],
            monthly_token_limit=50000,
            rate_limit_rpm=30,
        )
        bot_info = main_mod.tenancy.create_bot(
            tenant["id"],
            "Docs Bot",
            model="fake-model",
            strict_rag=True,
        )
        wkey = main_mod.tenancy.create_api_key(tenant["id"], key_type="widget", bot_id=bot_info["id"])
        expected_scope = f"{tenant['id']}__{bot_info['id']}"

        seen_msgs = []
        recall_users = []

        fake_provider = MagicMock()
        def _fake_stream(messages, stream=True):
            seen_msgs.append(messages)
            yield f"Answer #{len(seen_msgs)}"
        fake_provider.chat_stream.side_effect = _fake_stream

        fake_db = MagicMock()
        def _fake_recall(user_id, query_vector, limit=4):
            recall_users.append(user_id)
            return "Refund window is 30 days."
        fake_db.recall.side_effect = _fake_recall

        orig_db = main_mod.bot._db
        orig_store = main_mod.bot.store
        from app.core.storage import SQLiteStore
        temp_store = SQLiteStore(db_path=os.path.join(self._tmpdir.name, "widget_sessions.db"))
        main_mod.bot._db = fake_db
        main_mod.bot.store = temp_store
        try:
            with patch.object(main_mod.bot.provider_manager, "get_provider", return_value=fake_provider), \
                 patch("app.utils.compat.embed_or_none", return_value=[0.1, 0.2]), \
                 patch("app.main.is_module_enabled", return_value=True):
                r1 = self.client.post(
                    "/v1/widget/chat",
                    json={"message": "What is your refund policy?"},
                    headers={"X-API-Key": wkey["api_key"], "Origin": "https://rag.example"},
                )
                self.assertEqual(r1.status_code, 200)
                sid = r1.json()["session_id"]
                self.assertIn("Refund window is 30 days.", seen_msgs[0][0]["content"])

                r2 = self.client.post(
                    "/v1/widget/chat",
                    json={"message": "Can you repeat that briefly?", "session_id": sid},
                    headers={"X-API-Key": wkey["api_key"], "Origin": "https://rag.example"},
                )
                self.assertEqual(r2.status_code, 200)
                # Turn 2 replays turn 1 user + assistant messages!
                self.assertEqual(len(seen_msgs[1]), 4)  # system, user1, assistant1, user2
                self.assertEqual(seen_msgs[1][1]["content"], "What is your refund policy?")
                self.assertEqual(seen_msgs[1][2]["content"], "Answer #1")
                self.assertTrue(all(u == expected_scope for u in recall_users))
        finally:
            temp_store.close()
            main_mod.bot._db = orig_db
            main_mod.bot.store = orig_store

    def test_rename_session_route_and_dead_route_removed(self):
        from app.core.storage import SQLiteStore
        orig_store = main_mod.bot.store
        temp_store = SQLiteStore(db_path=os.path.join(self._tmpdir.name, "rename.db"))
        main_mod.bot.store = temp_store
        try:
            sid = self.client.post("/sessions/new").json()["id"]
            main_mod.bot.save_session("local_user", sid, force=True)
            r_ok = self.client.patch(f"/sessions/{sid}", json={"title": "My Renamed Chat"})
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["title"], "My Renamed Chat")
            loaded = temp_store.load_session("local_user", sid)
            self.assertEqual(loaded["title"], "My Renamed Chat")
            self.assertEqual(self.client.patch(f"/sessions/{sid}", json={"title": "   "}).status_code, 400)
            # Dead route removed
            self.assertEqual(self.client.get("/ollama-cloud-models").status_code, 404)
        finally:
            temp_store.close()
            main_mod.bot.store = orig_store

    def test_list_tenant_keys_metadata_only_and_isolation(self):
        t_a = self.client.post("/v1/tenants", json={"name": "Keys A"}).json()["tenant"]
        t_b = self.client.post("/v1/tenants", json={"name": "Keys B"}).json()["tenant"]
        k_a = self.client.post(f"/v1/tenants/{t_a['id']}/keys", json={"key_type": "admin", "name": "a-admin"}).json()["key"]
        headers_a = {"X-API-Key": k_a["api_key"]}

        r_list = self.client.get(f"/v1/tenants/{t_a['id']}/keys", headers=headers_a)
        self.assertEqual(r_list.status_code, 200)
        keys = r_list.json()["keys"]
        self.assertEqual(len(keys), 1)
        self.assertNotIn("key_hash", keys[0])
        self.assertNotIn("api_key", keys[0])
        self.assertEqual(keys[0]["key_prefix"], k_a["key_prefix"])

        # Cross-tenant denied
        self.assertEqual(self.client.get(f"/v1/tenants/{t_b['id']}/keys", headers=headers_a).status_code, 403)

    def test_widget_chat_stream_sse_history_and_usage(self):
        import json as _json
        from app.core.storage import SQLiteStore

        tenant = main_mod.tenancy.create_tenant(
            "Stream Co",
            allowed_modules=["chat"],
            allowed_origins=["https://stream.example"],
            monthly_token_limit=50000,
            rate_limit_rpm=30,
        )
        bot_info = main_mod.tenancy.create_bot(tenant["id"], "Stream Bot", model="fake-model")
        wkey = main_mod.tenancy.create_api_key(tenant["id"], key_type="widget", bot_id=bot_info["id"])

        seen_msgs = []
        fake_provider = MagicMock()
        def _fake_stream(messages, stream=True):
            seen_msgs.append(messages)
            yield "Hello "
            yield "stream!"
        fake_provider.chat_stream.side_effect = _fake_stream

        orig_store = main_mod.bot.store
        temp_store = SQLiteStore(db_path=os.path.join(self._tmpdir.name, "widget_stream.db"))
        main_mod.bot.store = temp_store
        try:
            with patch.object(main_mod.bot.provider_manager, "get_provider", return_value=fake_provider):
                r1 = self.client.post(
                    "/v1/widget/chat/stream",
                    json={"message": "First turn"},
                    headers={"X-API-Key": wkey["api_key"], "Origin": "https://stream.example"},
                )
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.headers.get("access-control-allow-origin"), "https://stream.example")
                events = []
                for line in r1.text.splitlines():
                    if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                        events.append(_json.loads(line[6:].strip()))
                tokens = "".join(e.get("token", "") for e in events)
                self.assertEqual(tokens, "Hello stream!")
                done_ev = next(e for e in events if e.get("type") == "done")
                sid = done_ev["session_id"]

                # Second turn replays persisted history
                fake_provider.chat_stream.side_effect = lambda messages, stream=True: (seen_msgs.append(messages) or iter(["Again!"]))
                r2 = self.client.post(
                    "/v1/widget/chat/stream",
                    json={"message": "Second turn", "session_id": sid},
                    headers={"X-API-Key": wkey["api_key"], "Origin": "https://stream.example"},
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(len(seen_msgs[1]), 4)
                self.assertEqual(seen_msgs[1][2]["content"], "Hello stream!")

                usage = self.client.get(f"/v1/bots/{bot_info['id']}/usage?tenant_id={tenant['id']}")
                self.assertGreater(usage.json()["totals"]["chat_tokens"], 0)
        finally:
            temp_store.close()
            main_mod.bot.store = orig_store

    def test_byok_provider_keys_and_widget_routing(self):
        import sqlite3
        t_a = self.client.post("/v1/tenants", json={"name": "BYOK A", "allowed_origins": ["https://a.example"]}).json()["tenant"]
        t_b = self.client.post("/v1/tenants", json={"name": "BYOK B"}).json()["tenant"]
        k_a = self.client.post(f"/v1/tenants/{t_a['id']}/keys", json={"key_type": "admin"}).json()["key"]
        headers_a = {"X-API-Key": k_a["api_key"]}

        # Save encrypted BYOK key for tenant A
        r_save = self.client.post(
            f"/v1/tenants/{t_a['id']}/providers",
            json={
                "provider_name": "groq",
                "provider_type": "openai_compatible",
                "base_url": "https://api.groq.com/openai/v1",
                "api_key": "gsk_secret_tenant_key_1234567890",
            },
            headers=headers_a,
        )
        self.assertEqual(r_save.status_code, 200)
        self.assertNotIn("api_key", r_save.json()["provider"])

        # Confirm plaintext is NOT in SQLite
        conn = sqlite3.connect(self.db_path)
        enc_val = conn.execute("SELECT api_key_enc FROM tenant_provider_keys WHERE tenant_id = ?", (t_a["id"],)).fetchone()[0]
        conn.close()
        self.assertNotIn("gsk_secret_tenant_key", enc_val)

        # List returns metadata only and isolates cross-tenant access
        r_list = self.client.get(f"/v1/tenants/{t_a['id']}/providers", headers=headers_a)
        self.assertEqual(r_list.status_code, 200)
        self.assertEqual(r_list.json()["providers"][0]["provider_name"], "groq")
        self.assertNotIn("api_key_enc", r_list.json()["providers"][0])
        self.assertEqual(self.client.get(f"/v1/tenants/{t_b['id']}/providers", headers=headers_a).status_code, 403)

        # Widget provider resolution uses tenant A's BYOK key instead of global ProviderManager
        bot_a = main_mod.tenancy.create_bot(t_a["id"], "BYOK Bot", model="groq:llama-3.3-70b-versatile")
        wkey_a = main_mod.tenancy.create_api_key(t_a["id"], key_type="widget", bot_id=bot_a["id"])
        seen_api_keys = []

        class FakeByokProvider:
            def __init__(self, model_id, api_key=None, base_url=None):
                seen_api_keys.append((model_id, api_key, base_url))

            def chat_stream(self, messages, stream=True):
                yield "BYOK reply"

        from app.core.storage import SQLiteStore
        orig_store = main_mod.bot.store
        temp_store = SQLiteStore(db_path=os.path.join(self._tmpdir.name, "byok_sess.db"))
        main_mod.bot.store = temp_store
        try:
            with patch.dict("app.core.providers.manager.PROVIDER_CLASSES", {"openai_compatible": FakeByokProvider}):
                r_chat = self.client.post(
                    "/v1/widget/chat",
                    json={"message": "Hello"},
                    headers={"X-API-Key": wkey_a["api_key"], "Origin": "https://a.example"},
                )
            self.assertEqual(r_chat.status_code, 200)
            self.assertEqual(r_chat.json()["reply"], "BYOK reply")
            self.assertEqual(seen_api_keys[0][1], "gsk_secret_tenant_key_1234567890")
        finally:
            temp_store.close()
            main_mod.bot.store = orig_store

        self.assertEqual(self.client.delete(f"/v1/tenants/{t_a['id']}/providers/groq", headers=headers_a).status_code, 200)

    def test_bot_document_upload_and_bm25_strict_rag(self):
        import shutil
        from app.core.storage import SQLiteStore

        tenant = main_mod.tenancy.create_tenant("Docs Co", allowed_modules=["chat", "rag"], allowed_origins=["https://docs.example"])
        bot_info = main_mod.tenancy.create_bot(tenant["id"], "FAQ Bot", model="fake-model", strict_rag=True)
        wkey = main_mod.tenancy.create_api_key(tenant["id"], key_type="widget", bot_id=bot_info["id"])
        docs_dir = main_mod._bot_docs_dir(tenant["id"], bot_info["id"])
        orig_store = main_mod.bot.store
        temp_store = SQLiteStore(db_path=os.path.join(self._tmpdir.name, "docs_sess.db"))
        main_mod.bot.store = temp_store
        seen_msgs = []
        fake_provider = MagicMock()
        fake_provider.chat_stream.side_effect = lambda messages, stream=True: (seen_msgs.append(messages) or iter(["From FAQ"]))
        try:
            with patch("app.utils.compat.embed_or_none", return_value=None):
                r_up = self.client.post(
                    f"/v1/bots/{bot_info['id']}/documents?tenant_id={tenant['id']}",
                    files={"file": ("shipping.md", b"# Shipping\nExpress delivery takes 2 business days.", "text/markdown")},
                )
                self.assertEqual(r_up.status_code, 200)
                self.assertEqual(r_up.json()["document"]["original_name"], "shipping.md")

                r_list = self.client.get(f"/v1/bots/{bot_info['id']}/documents?tenant_id={tenant['id']}")
                self.assertEqual(r_list.status_code, 200)
                self.assertEqual(len(r_list.json()["documents"]), 1)

                # Even with vector embeddings offline, BM25 sidecar fallback recalls the chunk!
                with patch.object(main_mod.bot.provider_manager, "get_provider", return_value=fake_provider), \
                     patch("app.main.is_module_enabled", return_value=True):
                    r_chat = self.client.post(
                        "/v1/widget/chat",
                        json={"message": "How long does express shipping take?"},
                        headers={"X-API-Key": wkey["api_key"], "Origin": "https://docs.example"},
                    )
                self.assertEqual(r_chat.status_code, 200)
                self.assertIn("2 business days", seen_msgs[0][0]["content"])
        finally:
            temp_store.close()
            main_mod.bot.store = orig_store
            if os.path.isdir(docs_dir):
                shutil.rmtree(docs_dir, ignore_errors=True)
            parent_dir = os.path.dirname(docs_dir)
            if os.path.isdir(parent_dir) and not os.listdir(parent_dir):
                os.rmdir(parent_dir)

    def test_widget_pre_token_failover(self):
        from app.core.providers.base import RATE_LIMIT, ProviderError
        from app.core.providers.model_router import ModelRouter
        from app.core.storage import SQLiteStore

        tenant = main_mod.tenancy.create_tenant("Failover Co", allowed_modules=["chat"], allowed_origins=["https://f.example"])
        bot_info = main_mod.tenancy.create_bot(tenant["id"], "Auto Bot", model="auto")
        wkey = main_mod.tenancy.create_api_key(tenant["id"], key_type="widget", bot_id=bot_info["id"])

        class BadProv:
            supports_vision = False
            supports_native_pdf = False
            supports_native_tools = False
            def chat_stream(self, messages, stream=True):
                raise ProviderError("429 busy", code=RATE_LIMIT, provider="bad")

        class GoodProv:
            supports_vision = False
            supports_native_pdf = False
            supports_native_tools = False
            def chat_stream(self, messages, stream=True):
                yield "Backup succeeded!"

        temp_router = ModelRouter(db_path=os.path.join(self._tmpdir.name, "wf_router.db"))
        temp_store = SQLiteStore(db_path=os.path.join(self._tmpdir.name, "wf_store.db"))
        orig_router, orig_store = main_mod.bot.model_router, main_mod.bot.store
        main_mod.bot.model_router, main_mod.bot.store = temp_router, temp_store
        temp_router.set_model_budget("m:bad", tpm_limit=50000, daily_limit=500000)
        temp_router.set_model_budget("m:good", tpm_limit=10000, daily_limit=100000)
        try:
            with patch.object(main_mod.bot, "get_available_models", return_value=["m:bad", "m:good"]), \
                 patch.object(main_mod.bot.provider_manager, "get_provider", side_effect=lambda mid: BadProv() if mid == "m:bad" else GoodProv()):
                r = self.client.post(
                    "/v1/widget/chat",
                    json={"message": "hello"},
                    headers={"X-API-Key": wkey["api_key"], "Origin": "https://f.example"},
                )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["reply"], "Backup succeeded!")
            self.assertGreater(temp_router.get_model_status("m:bad")["cooldown_seconds"], 0)
        finally:
            temp_router.close()
            temp_store.close()
            main_mod.bot.model_router, main_mod.bot.store = orig_router, orig_store


if __name__ == "__main__":
    unittest.main()
