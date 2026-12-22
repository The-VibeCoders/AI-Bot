import json
import os
import shutil
import tempfile
import unittest

from app.core.memory_manager import (
    compress_session_summary,
    extract_explicit_fact,
    should_embed_chat_turn,
)
from app.core.storage import SQLiteStore


class TestMemoryManager(unittest.TestCase):
    def test_should_embed_filters_noise(self):
        self.assertFalse(should_embed_chat_turn("hi"))
        self.assertFalse(should_embed_chat_turn("thanks!"))
        self.assertFalse(should_embed_chat_turn("ok"))
        self.assertTrue(should_embed_chat_turn("Our FastAPI server runs on port 8000 with SQLite persistence."))

    def test_extract_explicit_fact(self):
        self.assertEqual(extract_explicit_fact("Remember that I prefer concise answers."), "I prefer concise answers")
        self.assertEqual(extract_explicit_fact("Always use pytest for Python projects"), "Always use pytest for Python projects")
        self.assertIsNone(extract_explicit_fact("What is the capital of France?"))

    def test_compress_session_summary_keeps_recent_within_budget(self):
        dropped = [
            {"role": "user", "content": f"Request number {i} about feature {i}"}
            for i in range(1, 20)
        ]
        summary = compress_session_summary("", dropped, max_chars=250)
        self.assertLessEqual(len(summary), 250)
        self.assertIn("Request number 19", summary)


class TestSQLiteStorageAndMigration(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="doremon_sql_")
        self.db_path = os.path.join(self.tmpdir, "doremon.db")
        self.store = SQLiteStore(db_path=self.db_path)

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_session_project_and_fact_crud(self):
        self.store.save_session(
            user_id="u1",
            session_id="sess1",
            title="Test",
            messages=[{"role": "user", "content": "hello"}],
            attachments=[{"filename": "abc_doc.pdf", "displayName": "doc.pdf", "type": "pdf", "pdf_info": {"pages": 2}}],
            summary="Earlier summary",
        )
        loaded = self.store.load_session("u1", "sess1")
        self.assertEqual(loaded["summary"], "Earlier summary")
        self.assertEqual(loaded["messages"][0]["content"], "hello")
        self.assertEqual(loaded["attachments"][0]["pdf_info"]["pages"], 2)

        self.store.record_project("u1", "p1", "proj", "/tmp/proj")
        self.assertEqual(len(self.store.list_projects("u1")), 1)
        self.assertTrue(self.store.remove_project("u1", "p1"))
        self.assertEqual(self.store.list_projects("u1"), [])

        f1 = self.store.add_fact("u1", "Use FastAPI")
        f2 = self.store.add_fact("u1", "use fastapi")  # deduplicated
        self.assertEqual(f1["id"], f2["id"])
        self.assertEqual(len(self.store.list_facts("u1")), 1)
        self.assertTrue(self.store.delete_fact("u1", f1["id"]))
        self.assertEqual(self.store.list_facts("u1"), [])

        self.assertTrue(self.store.delete_session("u1", "sess1"))
        self.assertIsNone(self.store.load_session("u1", "sess1"))

    def test_non_destructive_idempotent_json_migration(self):
        s_dir = os.path.join(self.tmpdir, "sessions", "u1")
        p_dir = os.path.join(self.tmpdir, "projects")
        os.makedirs(s_dir, exist_ok=True)
        os.makedirs(p_dir, exist_ok=True)

        s_file = os.path.join(s_dir, "old123.json")
        with open(s_file, "w", encoding="utf-8") as f:
            json.dump({"id": "old123", "title": "Old", "messages": [{"role": "user", "content": "hi"}], "attachments": []}, f)
        p_file = os.path.join(p_dir, "u1.json")
        with open(p_file, "w", encoding="utf-8") as f:
            json.dump([{"id": "proj1", "name": "Demo", "path": "/tmp/demo", "timestamp": 1.0}], f)

        first = self.store.migrate_from_json(os.path.join(self.tmpdir, "sessions"), p_dir)
        second = self.store.migrate_from_json(os.path.join(self.tmpdir, "sessions"), p_dir)
        self.assertEqual(first, {"sessions": 1, "projects": 1})
        self.assertEqual(second, {"sessions": 0, "projects": 0})
        # Originals preserved
        self.assertTrue(os.path.isfile(s_file))
        self.assertTrue(os.path.isfile(p_file))


if __name__ == "__main__":
    unittest.main()
