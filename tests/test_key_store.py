import os
import shutil
import stat
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from app.core.providers import key_store


class TestKeyStoreHardening(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="doremon_keys_test_")
        self._orig_keys = key_store.KEYS_FILE
        self._orig_key = key_store.KEY_FILE
        key_store.KEYS_FILE = os.path.join(self.tmpdir, "provider_keys.json")
        key_store.KEY_FILE = os.path.join(self.tmpdir, ".secret_key")

    def tearDown(self):
        key_store.KEYS_FILE = self._orig_keys
        key_store.KEY_FILE = self._orig_key
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_files_written_with_private_permissions(self):
        key_store.save_provider("custom", "openai_compatible", "sk-test-123456", "http://localhost:9000/v1")
        for path in (key_store.KEY_FILE, key_store.KEYS_FILE):
            mode = stat.S_IMODE(os.stat(path).st_mode)
            self.assertEqual(mode, 0o600, f"Expected 0600 on {path}, got {oct(mode)}")
        self.assertEqual(key_store.get_key("custom"), "sk-test-123456")

    def test_decrypt_failure_raises_instead_of_returning_ciphertext(self):
        with self.assertRaises(ValueError):
            key_store._decrypt("not-valid-fernet-ciphertext")

    def test_default_providers_include_mistral_and_cohere(self):
        self.assertIn("mistral", key_store.DEFAULT_PROVIDERS)
        self.assertIn("cohere", key_store.DEFAULT_PROVIDERS)

    def test_detect_models_mistral_and_cohere(self):
        mistral_resp = MagicMock()
        mistral_resp.data = [MagicMock(id="mistral-large-latest")]
        mistral_cls = MagicMock(return_value=MagicMock(models=MagicMock(list=MagicMock(return_value=mistral_resp))))

        cohere_item = MagicMock()
        cohere_item.name = "command-r-plus"
        cohere_resp = MagicMock(models=[cohere_item])
        cohere_cls = MagicMock(return_value=MagicMock(models=MagicMock(list=MagicMock(return_value=cohere_resp))))

        with patch("mistralai.client.Mistral", mistral_cls):
            self.assertEqual(key_store.detect_models("mistral", "k"), ["mistral-large-latest"])
        with patch("cohere.ClientV2", cohere_cls):
            self.assertEqual(key_store.detect_models("cohere", "k"), ["command-r-plus"])

    def test_env_var_provider_fallback_and_whitespace_strip(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "  gsk_env_key_123  ", "GROQ_MODELS": "llama-test"}):
            self.assertEqual(key_store.get_key("groq"), "gsk_env_key_123")
            self.assertEqual(key_store.get_provider_type("groq"), "openai_compatible")
            self.assertEqual(key_store.get_base_url("groq"), "https://api.groq.com/openai/v1")
            self.assertEqual(key_store.get_provider_for_model("llama-test"), "groq")
            names = [p["name"] for p in key_store.list_providers()]
            self.assertIn("groq", names)
            models = key_store.list_cloud_models()
            self.assertIn({"model": "llama-test", "provider": "groq"}, models)

    def test_openai_compatible_empty_key_raises_clear_auth_error(self):
        from app.core.providers.base import AUTH_ERROR, ProviderError
        from app.core.providers.openai_compatible_provider import OpenAICompatibleProvider

        prov = OpenAICompatibleProvider("openrouter/free", api_key="   ", base_url="https://openrouter.ai/api/v1")
        with self.assertRaises(ProviderError) as ctx:
            list(prov.chat_stream([{"role": "user", "content": "hi"}]))
        self.assertEqual(ctx.exception.code, AUTH_ERROR)
        self.assertIn("missing", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
