import json
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.agent import LocalDoremonMaster
from app.core.providers.base import AUTH_ERROR, PROVIDER_UNAVAILABLE, RATE_LIMIT, ProviderError
from app.core.providers.model_router import AUTO_MODEL_ID, ModelRouter, parse_retry_after_seconds


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float):
        self.t += seconds


class TestModelRouter(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "router.db")
        self.clock = _FakeClock()
        self.router = ModelRouter(db_path=self.db_path, time_fn=self.clock)

    def tearDown(self):
        self.router.close()
        self._tmpdir.cleanup()

    def test_parse_retry_after_seconds(self):
        self.assertEqual(parse_retry_after_seconds("Please try again in 1m30s", RATE_LIMIT), 90.0)
        self.assertEqual(parse_retry_after_seconds("Retry-After: 42", RATE_LIMIT), 42.0)
        self.assertEqual(parse_retry_after_seconds("Daily quota exceeded (TPD)", RATE_LIMIT), 900.0)
        self.assertEqual(parse_retry_after_seconds("503 overloaded", PROVIDER_UNAVAILABLE), 30.0)
        self.assertEqual(parse_retry_after_seconds("401 invalid key", AUTH_ERROR), 600.0)

    def test_ranks_by_remaining_tokens_and_headers_and_cooldown(self):
        self.router.set_model_budget("groq:low", tpm_limit=1000, daily_limit=1000)
        self.router.set_model_budget("openai:high", tpm_limit=10000, daily_limit=10000)
        self.router.record_success("groq:low", prompt_tokens=600, completion_tokens=300)

        # openai:high has far more remaining tokens -> wins!
        best = self.router.select_best(["groq:low", "openai:high"], needed_tokens=500)
        self.assertEqual(best["model_id"], "openai:high")

        # Provider headers override estimate while fresh
        self.router.record_rate_limit_headers("openai:high", {
            "x-ratelimit-remaining-tokens": "50",
            "x-ratelimit-limit-tokens": "10000",
        })
        st = self.router.get_model_status("openai:high")
        self.assertEqual(st["source"], "header")
        self.assertEqual(st["remaining_tokens"], 50)

        # Once header expires (>120s), router falls back to tracked estimate
        self.clock.advance(125.0)
        st2 = self.router.get_model_status("openai:high")
        self.assertEqual(st2["source"], "tracked")
        self.assertEqual(st2["remaining_tokens"], 10000)

        # Failure places model in cooldown and excludes it
        self.router.record_failure("openai:high", RATE_LIMIT, "Please try again in 45s")
        self.assertGreater(self.router.get_model_status("openai:high")["cooldown_seconds"], 0)
        fallback = self.router.select_best(["groq:low", "openai:high"], needed_tokens=50)
        self.assertEqual(fallback["model_id"], "groq:low")

        # Manual reset clears cooldown
        self.router.reset_cooldown("openai:high")
        self.assertEqual(self.router.get_model_status("openai:high")["cooldown_seconds"], 0)

    def test_daily_usage_persists_across_reload(self):
        self.router.set_model_budget("openrouter:free", tpm_limit=50000, daily_limit=100000)
        self.router.record_success("openrouter:free", prompt_tokens=1200, completion_tokens=800)
        self.router.close()

        reloaded = ModelRouter(db_path=self.db_path, time_fn=self.clock)
        try:
            st = reloaded.get_model_status("openrouter:free")
            self.assertEqual(st["used_today"], 2000)
            self.assertEqual(st["remaining_tokens"], 50000)  # min(50k tpm, 98k daily)
        finally:
            reloaded.close()
        self.router = ModelRouter(db_path=self.db_path, time_fn=self.clock)

    def test_vision_and_tool_capability_filtering(self):
        class TextOnly:
            supports_vision = False
            supports_native_pdf = False
            supports_native_tools = False

        class VisionTools:
            supports_vision = True
            supports_native_pdf = False
            supports_native_tools = True

        class FakePM:
            def get_provider(self, mid):
                return VisionTools() if mid == "gemini:vision" else TextOnly()

        best_vis = self.router.select_best(
            ["groq:text", "gemini:vision"],
            requires_vision=True,
            provider_manager=FakePM(),
        )
        self.assertEqual(best_vis["model_id"], "gemini:vision")

        best_tools = self.router.select_best(
            ["groq:text", "gemini:vision"],
            requires_tools=True,
            provider_manager=FakePM(),
        )
        self.assertEqual(best_tools["model_id"], "gemini:vision")


class TestAgentAutoFailoverAndRoutes(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "agent_router.db")
        self.inst = LocalDoremonMaster(db_path=self.db_path)

    def tearDown(self):
        self.inst.model_router.close()
        self.inst.store.close()
        self._tmpdir.cleanup()

    def test_auto_mode_fails_over_on_rate_limit_before_output(self):
        class RateLimitedProvider:
            supports_vision = False
            supports_native_pdf = False
            supports_native_tools = False

            def chat_stream(self, messages, stream=True, **kwargs):
                raise ProviderError("429 Too Many Requests. Try again in 30s", code=RATE_LIMIT, provider="groq")

        class HealthyProvider:
            supports_vision = False
            supports_native_pdf = False
            supports_native_tools = False
            last_rate_limit_headers = {"x-ratelimit-remaining-tokens": "9000", "x-ratelimit-limit-tokens": "10000"}

            def chat_stream(self, messages, stream=True, **kwargs):
                yield "Recovered cleanly!"

        def fake_get_provider(mid):
            return RateLimitedProvider() if mid == "groq:busy" else HealthyProvider()

        self.inst.switch_model("u_auto", AUTO_MODEL_ID)
        # Make groq:busy rank higher initially so we actually exercise failover
        self.inst.model_router.set_model_budget("groq:busy", tpm_limit=50000, daily_limit=500000)
        self.inst.model_router.set_model_budget("openai:backup", tpm_limit=10000, daily_limit=100000)
        self.inst.model_router.record_success("groq:busy", prompt_tokens=10, completion_tokens=10)

        with patch.object(self.inst, "get_available_models", return_value=["groq:busy", "openai:backup"]), \
             patch.object(self.inst.provider_manager, "get_provider", side_effect=fake_get_provider), \
             patch("app.core.agent.embed_or_none", return_value=None), \
             patch("app.core.agent.is_module_enabled", return_value=False):
            events = [json.loads(e) for e in self.inst.chat_stream("u_auto", "Hello auto router")]

        tokens = "".join(e.get("token", "") for e in events)
        status_events = [e for e in events if e.get("type") == "model_status"]
        self.assertIn("Recovered cleanly!", tokens)
        self.assertGreaterEqual(len(status_events), 2)
        self.assertIn("failover", status_events[-1]["reason"])
        # groq:busy placed in cooldown; openai:backup recorded fresh header tokens
        self.assertGreater(self.inst.model_router.get_model_status("groq:busy")["cooldown_seconds"], 0)
        backup_st = self.inst.model_router.get_model_status("openai:backup")
        self.assertEqual(backup_st["source"], "header")
        self.assertEqual(backup_st["remaining_tokens"], 9000)

    def test_models_status_budget_and_reset_routes(self):
        client = TestClient(main_mod.app)
        temp_router = ModelRouter(db_path=os.path.join(self._tmpdir.name, "routes_router.db"))
        orig_router = main_mod.bot.model_router
        main_mod.bot.model_router = temp_router
        try:
            with patch.object(main_mod.bot, "get_available_models", return_value=["openai:gpt-4o"]):
                r_budget = client.post("/models/budget", json={"model_id": "openai:gpt-4o", "tpm_limit": 25000, "daily_limit": 100000})
                self.assertEqual(r_budget.status_code, 200)
                self.assertEqual(r_budget.json()["status"]["limit_tokens"], 25000)

                r_status = client.get("/models/status")
                self.assertEqual(r_status.status_code, 200)
                self.assertEqual(r_status.json()["recommended"], "openai:gpt-4o")

                r_reset = client.post("/models/reset-cooldown?model_id=openai:gpt-4o")
                self.assertEqual(r_reset.status_code, 200)

                r_models = client.get("/models")
                self.assertEqual(r_models.status_code, 200)
                self.assertIn("router_status", r_models.json())
        finally:
            temp_router.close()
            main_mod.bot.model_router = orig_router

    def test_call_with_rate_limit_headers_captures_real_sdk_wrapper(self):
        from app.core.providers.base import call_with_rate_limit_headers

        class FakeRawResp:
            headers = {
                "x-ratelimit-remaining-tokens": "4200",
                "x-ratelimit-limit-tokens": "10000",
                "retry-after": "5",
                "content-type": "text/event-stream",
            }

            def parse(self):
                return ["ok"]

        class FakeRawResource:
            def create(self, **kwargs):
                return FakeRawResp()

        class FakeResource:
            with_raw_response = FakeRawResource()

            def create(self, **kwargs):
                raise AssertionError("Should prefer with_raw_response.create")

        class DummyProvider:
            last_rate_limit_headers = {}

        p = DummyProvider()
        res = call_with_rate_limit_headers(p, FakeResource(), model="x")
        self.assertEqual(res, ["ok"])
        self.assertEqual(p.last_rate_limit_headers["x-ratelimit-remaining-tokens"], "4200")
        self.assertEqual(p.last_rate_limit_headers["retry-after"], "5")
        self.assertNotIn("content-type", p.last_rate_limit_headers)


if __name__ == "__main__":
    unittest.main()
