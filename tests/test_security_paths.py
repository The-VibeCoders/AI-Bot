import os
import shutil
import tempfile
import unittest

from fastapi.testclient import TestClient

from app.core.security import is_valid_session_id, resolve_within, safe_filename
from app.personalities.coding_agent import CodingAgentPersonality


class TestSecurityHelpers(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp(prefix="doremon_sec_base_")
        self.outside = tempfile.mkdtemp(prefix="doremon_sec_out_")
        self.outside_file = os.path.join(self.outside, "secret.txt")
        with open(self.outside_file, "w") as f:
            f.write("top secret")

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)
        shutil.rmtree(self.outside, ignore_errors=True)

    def test_resolve_within_allows_child(self):
        child = os.path.join(self.base, "sub", "file.txt")
        self.assertTrue(resolve_within(self.base, child).startswith(os.path.realpath(self.base)))

    def test_resolve_within_blocks_traversal_and_absolute(self):
        with self.assertRaises(ValueError):
            resolve_within(self.base, os.path.join(self.base, "..", "etc", "passwd"))
        with self.assertRaises(ValueError):
            resolve_within(self.base, self.outside_file)
        with self.assertRaises(ValueError):
            resolve_within("", "foo.txt")

    def test_resolve_within_blocks_symlink_escape(self):
        link = os.path.join(self.base, "link.txt")
        os.symlink(self.outside_file, link)
        with self.assertRaises(ValueError):
            resolve_within(self.base, link)

    def test_safe_filename(self):
        self.assertEqual(safe_filename("../../etc/passwd"), "passwd")
        self.assertEqual(safe_filename(r"C:\evil\foo.png"), "foo.png")
        for bad in ("", None, ".", "..", "/"):
            with self.assertRaises(ValueError):
                safe_filename(bad)

    def test_is_valid_session_id(self):
        self.assertTrue(is_valid_session_id("abc123_def-456"))
        for bad in ("", None, "null", "undefined", "../evil", "a/b", "a.json"):
            self.assertFalse(is_valid_session_id(bad), f"Expected invalid: {bad}")


class TestCodingAgentPathJail(unittest.TestCase):
    def setUp(self):
        self.work_dir = tempfile.mkdtemp(prefix="doremon_work_")
        self.outside = tempfile.mkdtemp(prefix="doremon_outside_")
        self.secret = os.path.join(self.outside, "secret.txt")
        with open(self.secret, "w") as f:
            f.write("secret")
        self.agent = CodingAgentPersonality()

    def tearDown(self):
        shutil.rmtree(self.work_dir, ignore_errors=True)
        shutil.rmtree(self.outside, ignore_errors=True)

    def test_blocks_escape_attempts(self):
        res_abs = self.agent.execute_tool("read_file", {"filepath": self.secret}, self.work_dir)
        self.assertIn("Access denied", res_abs)

        res_rel = self.agent.execute_tool("write_file", {"filepath": "../pwn.txt", "content": "x"}, self.work_dir)
        self.assertIn("Access denied", res_rel)

        res_list = self.agent.execute_tool("list_directory", {"path": self.outside}, self.work_dir)
        self.assertIn("Access denied", res_list)

        res_unset = self.agent.execute_tool("read_file", {"filepath": "a.txt"}, "")
        self.assertIn("Access denied", res_unset)

        link = os.path.join(self.work_dir, "escape.txt")
        os.symlink(self.secret, link)
        res_sym = self.agent.execute_tool("read_file", {"filepath": "escape.txt"}, self.work_dir)
        self.assertIn("Access denied", res_sym)

    def test_allows_normal_file_ops_inside_work_dir(self):
        self.assertIn("[SUCCESS]", self.agent.execute_tool("write_file", {"filepath": "hello.txt", "content": "hi"}, self.work_dir))
        self.assertEqual(self.agent.execute_tool("read_file", {"filepath": "hello.txt"}, self.work_dir), "hi")
        self.assertIn("[SUCCESS]", self.agent.execute_tool("patch_file", {"filepath": "hello.txt", "find": "hi", "replace": "bye"}, self.work_dir))
        self.assertEqual(self.agent.execute_tool("read_file", {"filepath": "hello.txt"}, self.work_dir), "bye")
        self.assertIn("hello.txt", self.agent.execute_tool("list_directory", {"path": "."}, self.work_dir))

    def test_execute_shell_uses_work_dir(self):
        out = self.agent.execute_tool("execute_shell", {"command": "pwd"}, self.work_dir)
        self.assertIn(os.path.realpath(self.work_dir), out)
        self.assertIn("[ERROR]", self.agent.execute_tool("execute_shell", {"command": "pwd"}, ""))
        self.assertIn("[ERROR]", self.agent.execute_tool("execute_shell", {"command": "   "}, self.work_dir))

    def test_sidebar_ui_escapes_work_dir(self):
        rendered = self.agent.get_sidebar_ui({"work_dir": '"><script>alert(1)</script>'})
        self.assertNotIn("<script>", rendered)
        self.assertIn("&quot;&gt;&lt;script&gt;alert(1)&lt;/script&gt;", rendered)


class TestMainRoutePathGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._preexisting = {
            d for d in ("chroma_db", "sessions", "projects", "uploads", "images", os.path.join("static", "thumbnails"))
            if os.path.exists(d)
        }
        import app.main as main_mod
        cls.client = TestClient(main_mod.app)

    @classmethod
    def tearDownClass(cls):
        for d in ("sessions", "projects", "uploads", "images", os.path.join("static", "thumbnails")):
            if d not in cls._preexisting and os.path.isdir(d) and not os.listdir(d):
                os.rmdir(d)
        if "chroma_db" not in cls._preexisting and os.path.isdir("chroma_db"):
            shutil.rmtree("chroma_db", ignore_errors=True)

    def test_blocks_secret_and_traversal_on_images_and_uploads(self):
        self.assertEqual(self.client.get("/images/.secret_key").status_code, 400)
        self.assertEqual(self.client.get("/images/provider_keys.json").status_code, 400)
        self.assertEqual(self.client.get("/images/nonexistent.png").status_code, 404)
        self.assertEqual(self.client.get("/uploads/nonexistent.txt").status_code, 404)
        self.assertIn(self.client.get("/uploads/..%2FREADME.md").status_code, (400, 404))
        self.assertEqual(self.client.get("/uploads/..%5CREADME.md").status_code, 400)

    def test_blocks_invalid_image_edit_paths(self):
        r1 = self.client.post("/image/edit", json={"action": "grayscale", "filepath": "/etc/passwd"})
        self.assertEqual(r1.status_code, 400)
        r2 = self.client.post("/image/ai-edit", json={"filepath": "/tmp/../../etc/passwd.png", "prompt": "x"})
        self.assertEqual(r2.status_code, 400)

    def test_blocks_invalid_session_ids(self):
        self.assertEqual(self.client.post("/sessions/bad.id").status_code, 400)
        self.assertEqual(self.client.delete("/sessions/bad.id").status_code, 400)

    def test_cors_and_default_host(self):
        from app.core.config import HOST
        self.assertEqual(HOST, "127.0.0.1")
        evil = self.client.options("/", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
        self.assertNotEqual(evil.headers.get("access-control-allow-origin"), "*")
        self.assertNotEqual(evil.headers.get("access-control-allow-origin"), "https://evil.example")
        ok = self.client.options("/", headers={"Origin": "http://localhost:8000", "Access-Control-Request-Method": "GET"})
        self.assertEqual(ok.headers.get("access-control-allow-origin"), "http://localhost:8000")


if __name__ == "__main__":
    unittest.main()
