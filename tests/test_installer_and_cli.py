import json
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.cli_entry as cli_entry
import app.main as main_mod
from app.core.installer import (
    detect_hardware,
    read_env_file,
    resolve_preset_modules,
    run_doctor,
    write_env_config,
)
from app.core.modules import extras_for_modules


class TestInstallerAndCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.env_path = os.path.join(self._tmp.name, ".env")

    def tearDown(self):
        self._tmp.cleanup()

    def test_write_env_preserves_existing_keys_and_comments(self):
        with open(self.env_path, "w", encoding="utf-8") as f:
            f.write("# Keep me\nCUSTOM_KEY=hello\nDOREMON_PORT=8000\n")

        updated = write_env_config(self.env_path, {
            "DOREMON_PORT": "9000",
            "DOREMON_ENABLED_MODULES": "chat,website_bot,rag",
        })
        with open(self.env_path, encoding="utf-8") as f:
            raw = f.read()
        self.assertIn("# Keep me", raw)
        self.assertEqual(updated["CUSTOM_KEY"], "hello")
        self.assertEqual(updated["DOREMON_PORT"], "9000")
        self.assertEqual(updated["DOREMON_ENABLED_MODULES"], "chat,website_bot,rag")

    def test_resolve_presets_and_extras(self):
        self.assertEqual(resolve_preset_modules("minimal"), ["chat"])
        self.assertEqual(resolve_preset_modules("website-bot"), ["chat", "website_bot", "rag"])
        self.assertEqual(resolve_preset_modules(modules_csv="rag,images"), ["chat", "rag", "images"])
        self.assertEqual(extras_for_modules(["chat", "website_bot", "rag"]), ["crawler", "rag"])
        self.assertEqual(extras_for_modules(["chat"]), [])
        with self.assertRaises(ValueError):
            resolve_preset_modules("nonexistent")

    def test_detect_hardware_parses_nvidia_smi(self):
        with patch("app.core.installer.shutil.which", side_effect=lambda name: "/usr/bin/" + name if name in ("nvidia-smi", "uv", "git") else None), \
             patch("app.core.installer.subprocess.check_output", return_value="NVIDIA GeForce RTX 3050 Ti, 4096\n"), \
             patch("app.core.installer._probe_ollama", return_value=False):
            hw = detect_hardware(self._tmp.name)
        self.assertTrue(hw["gpu"]["detected"])
        self.assertEqual(hw["gpu"]["vram_gb"], 4.0)
        self.assertTrue(hw["uv_installed"])
        self.assertFalse(hw["ollama_running"])

    def test_setup_modules_and_doctor_cli_flows(self):
        rc = cli_entry.main([
            "setup", "--dir", self._tmp.name, "--preset", "website-bot", "--non-interactive", "--port", "8081",
        ])
        self.assertEqual(rc, 0)
        env = read_env_file(self.env_path)
        self.assertEqual(env["DOREMON_ENABLED_MODULES"], "chat,website_bot,rag")
        self.assertEqual(env["DOREMON_PORT"], "8081")

        # Enable & disable optional module
        self.assertEqual(cli_entry.main(["modules", "enable", "pdf_gen", "--dir", self._tmp.name]), 0)
        self.assertIn("pdf_gen", read_env_file(self.env_path)["DOREMON_ENABLED_MODULES"])
        self.assertEqual(cli_entry.main(["modules", "disable", "pdf_gen", "--dir", self._tmp.name]), 0)
        self.assertNotIn("pdf_gen", read_env_file(self.env_path)["DOREMON_ENABLED_MODULES"])
        # Cannot disable core chat
        self.assertEqual(cli_entry.main(["modules", "disable", "chat", "--dir", self._tmp.name]), 1)

        # Doctor healthy when modules are installed, unhealthy when missing
        with patch("app.core.installer._is_importable", return_value=True), \
             patch("app.core.installer._probe_ollama", return_value=False):
            report_ok = run_doctor(base_dir=self._tmp.name, env_path=self.env_path)
        self.assertTrue(report_ok["healthy"])

        with patch("app.core.installer._is_importable", return_value=False), \
             patch("app.core.installer._probe_ollama", return_value=False):
            report_bad = run_doctor(base_dir=self._tmp.name, env_path=self.env_path)
        self.assertFalse(report_bad["healthy"])
        self.assertGreaterEqual(report_bad["errors"], 1)

    def test_website_bot_module_gating(self):
        client = TestClient(main_mod.app)
        with patch.dict(os.environ, {"DOREMON_ENABLED_MODULES": "chat"}):
            self.assertEqual(client.get("/portal").status_code, 403)
        with patch.dict(os.environ, {"DOREMON_ENABLED_MODULES": "chat,website_bot"}):
            self.assertEqual(client.get("/portal").status_code, 200)
            self.assertIn("p-crawl-btn", client.get("/").text)
            self.assertEqual(client.get("/models").status_code, 404)
            self.assertEqual(client.get("/ready").status_code, 200)

    def test_server_init_and_bootstrap_admin(self):
        rc = cli_entry.main([
            "server", "init",
            "--dir", self._tmp.name,
            "--domain", "bot.acme.test",
            "--preset", "website-bot",
        ])
        self.assertEqual(rc, 0)
        env = read_env_file(self.env_path)
        self.assertEqual(env["DOREMON_AUTH_REQUIRED"], "true")
        self.assertEqual(env["DOREMON_ALLOWED_ORIGINS"], "https://bot.acme.test")
        self.assertEqual(env["DOREMON_SECRET_KEY_PATH"], "/app/data/.secret_key")
        with open(os.path.join(self._tmp.name, "Caddyfile"), encoding="utf-8") as cf:
            caddy = cf.read()
        self.assertIn("bot.acme.test", caddy)
        self.assertIn("flush_interval -1", caddy)

        db_path = os.path.join(self._tmp.name, "data", "doremon.db")
        rc_boot = cli_entry.main([
            "server", "bootstrap-admin",
            "--db-path", db_path,
            "--name", "Acme Admin",
            "--origin", "https://bot.acme.test",
        ])
        self.assertEqual(rc_boot, 0)
        from app.core.tenancy import TenancyStore
        st = TenancyStore(db_path=db_path)
        try:
            tenants = st.list_tenants()
            self.assertEqual(len(tenants), 1)
            self.assertEqual(tenants[0]["name"], "Acme Admin")
            keys = st.list_api_keys(tenants[0]["id"])
            self.assertEqual(len(keys), 1)
            self.assertEqual(keys[0]["key_type"], "admin")
        finally:
            st.close()


if __name__ == "__main__":
    unittest.main()
