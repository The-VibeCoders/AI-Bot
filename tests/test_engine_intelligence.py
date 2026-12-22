import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import chromadb
import pymupdf

from app.core.database import ChromaMemoryDB
from app.core.project_map import build_project_map
from app.core.understanding import (
    plan_turn,
    repair_and_parse_json,
    strip_tool_call_blocks,
    validate_tool_call,
)
from app.personalities.coding_agent import CodingAgentPersonality
from app.services.hybrid_search import bm25_scores, rank_chunks_hybrid, rrf_fuse
from app.services.pdf_service import ingest_pdf_detailed


class TestLayer1SelfVerifyingCodingAgent(unittest.TestCase):
    def setUp(self):
        self.work_dir = tempfile.mkdtemp(prefix="doremon_l1_")
        self.ca = CodingAgentPersonality()

    def tearDown(self):
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def test_project_map_detects_stack_entrypoints_and_skips_noise(self):
        with open(os.path.join(self.work_dir, "requirements.txt"), "w") as f:
            f.write("fastapi\n")
        with open(os.path.join(self.work_dir, "main.py"), "w") as f:
            f.write("print('ok')\n")
        os.makedirs(os.path.join(self.work_dir, "tests"), exist_ok=True)
        os.makedirs(os.path.join(self.work_dir, "node_modules"), exist_ok=True)
        with open(os.path.join(self.work_dir, "node_modules", "junk.js"), "w") as f:
            f.write("ignored")

        pmap = build_project_map(self.work_dir)
        self.assertIn("Python (requirements.txt)", pmap)
        self.assertIn("main.py", pmap)
        self.assertIn("tests/", pmap)
        self.assertNotIn("junk.js", pmap)

    def test_write_and_patch_auto_verify_syntax(self):
        ok_res = self.ca.execute_tool("write_file", {"filepath": "good.py", "content": "x = 1 + 2\n"}, self.work_dir)
        self.assertIn("Syntax check: OK (Python)", ok_res)

        bad_res = self.ca.execute_tool("write_file", {"filepath": "bad.py", "content": "def broken(:\n"}, self.work_dir)
        self.assertIn("Syntax check: ERROR", bad_res)

        json_bad = self.ca.execute_tool("write_file", {"filepath": "bad.json", "content": "{bad}"}, self.work_dir)
        self.assertIn("Syntax check: ERROR", json_bad)

    def test_patch_file_gives_fuzzy_hint_on_mismatch(self):
        self.ca.execute_tool(
            "write_file",
            {"filepath": "svc.py", "content": "def compute(a, b):\n    return a + b\n"},
            self.work_dir,
        )
        miss = self.ca.execute_tool(
            "patch_file",
            {"filepath": "svc.py", "find": "def compute(a, b):\n    return a - b", "replace": "pass"},
            self.work_dir,
        )
        self.assertIn("Closest match (lines 1-2", miss)
        self.assertIn("return a + b", miss)

    def test_undo_file_edit_restores_and_removes_new_files(self):
        # 1. Existing file edit rollback
        self.ca.execute_tool("write_file", {"filepath": "note.txt", "content": "v1"}, self.work_dir)
        self.ca.execute_tool("patch_file", {"filepath": "note.txt", "find": "v1", "replace": "v2"}, self.work_dir)
        self.assertEqual(self.ca.execute_tool("read_file", {"filepath": "note.txt"}, self.work_dir), "v2")

        res = self.ca.execute_tool("undo_file_edit", {"filepath": "note.txt"}, self.work_dir)
        self.assertIn("[SUCCESS]", res)
        self.assertEqual(self.ca.execute_tool("read_file", {"filepath": "note.txt"}, self.work_dir), "v1")

        # 2. Newly created file rollback removes it
        res_del = self.ca.execute_tool("undo_file_edit", {}, self.work_dir)
        self.assertIn("Removed newly created file note.txt", res_del)
        self.assertFalse(os.path.exists(os.path.join(self.work_dir, "note.txt")))


class TestLayer2HybridSearchAndDedup(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="doremon_l2_")
        self.db = ChromaMemoryDB.__new__(ChromaMemoryDB)
        self.db.db_path = self.tmpdir
        self.db.client = chromadb.PersistentClient(path=self.tmpdir)
        self.db.collection = self.db.client.get_or_create_collection(
            name="doremon_memories", metadata={"hnsw:space": "cosine"}
        )

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_bm25_and_rrf_rank_exact_id_first(self):
        chunks = [
            "General overview of our quarterly roadmap and product milestones.",
            "Invoice INV_99482 total amount due is $1,250.00 payable within 30 days.",
            "Customer support policy and refund guidelines for annual plans.",
        ]
        scores = bm25_scores(chunks, "INV_99482 amount")
        self.assertGreater(scores[1], scores[0])
        self.assertGreater(scores[1], scores[2])

        fused = rrf_fuse([[1, 0, 2], [2, 1, 0]])
        self.assertEqual(fused[0], 1)

        hybrid = rank_chunks_hybrid(chunks, "INV_99482", vector_ranked_indices=[0, 1])
        self.assertEqual(hybrid[0], 1)

    def test_ingest_pdf_deduplicates_identical_file_hash(self):
        pdf_path = os.path.join(self.tmpdir, "policy.pdf")
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Company security policy requires MFA on all production accounts and quarterly audits.")
        doc.save(pdf_path)
        doc.close()

        with patch("app.core.database._embed", return_value=[0.25] * 4):
            first = ingest_pdf_detailed(pdf_path, self.db, "local_user", "s1")
            second = ingest_pdf_detailed(pdf_path, self.db, "local_user", "s1")

        self.assertFalse(first["deduplicated"])
        self.assertEqual(first["vectorized_chunks"], 1)
        self.assertTrue(second["deduplicated"])
        self.assertEqual(second["vectorized_chunks"], 0)
        self.assertEqual(self.db.collection.count(), 1)


class TestLayer3UnderstandingAndValidation(unittest.TestCase):
    def test_plan_turn_routes_and_allocates_budgets(self):
        p_img = plan_turn("create an image of a snowy mountain")
        self.assertEqual(p_img.primary_intent, "image_gen")
        self.assertEqual(p_img.image_prompt, "a snowy mountain")

        p_doc = plan_turn("summarize this pdf", has_session_docs=True, total_budget=10000)
        self.assertIn("doc_qa", p_doc.intents)
        self.assertTrue(p_doc.is_summary)
        self.assertFalse(p_doc.needs_web_search)
        self.assertEqual(p_doc.budgets["docs"], 8500)
        self.assertEqual(p_doc.budgets["web"], 0)

        p_url = plan_turn("read https://example.com/article please")
        self.assertIn("url_read", p_url.intents)
        self.assertEqual(p_url.urls, ["https://example.com/article"])

    def test_repair_and_parse_json_handles_sloppy_output(self):
        sloppy = "{'name': 'read_file', 'arguments': {'filepath': 'a.py', 'start_line': 1,}}"
        self.assertEqual(
            repair_and_parse_json(sloppy),
            {"name": "read_file", "arguments": {"filepath": "a.py", "start_line": 1}},
        )
        py_bools = '{"name": "git_diff", "arguments": {"staged": True,}}'
        self.assertEqual(
            repair_and_parse_json(py_bools),
            {"name": "git_diff", "arguments": {"staged": True}},
        )

    def test_validate_tool_call_enforces_schema_and_types(self):
        schemas = CodingAgentPersonality().tools
        ok, err = validate_tool_call("read_file", {"filepath": "a.py", "start_line": 10}, schemas)
        self.assertTrue(ok)
        self.assertIsNone(err)

        bad_missing, msg1 = validate_tool_call("read_file", {}, schemas)
        self.assertFalse(bad_missing)
        self.assertIn("filepath", msg1)

        bad_type, msg2 = validate_tool_call("read_file", {"filepath": "a.py", "start_line": True}, schemas)
        self.assertFalse(bad_type)
        self.assertIn("integer", msg2)

        bad_tool, msg3 = validate_tool_call("nonexistent_tool", {}, schemas)
        self.assertFalse(bad_tool)
        self.assertIn("Unknown tool", msg3)

    def test_strip_tool_call_blocks_cleans_saved_reply(self):
        raw = (
            "Checking your file.\n"
            '```tool_call\n{"name": "read_file", "arguments": {"filepath": "a.py"}}\n```\n'
            'Legacy: [[TOOL_CALL: git_status()]]\n'
            "Done!"
        )
        cleaned = strip_tool_call_blocks(raw)
        self.assertNotIn("```tool_call", cleaned)
        self.assertNotIn("[[TOOL_CALL:", cleaned)
        self.assertIn("Checking your file.", cleaned)
        self.assertIn("Done!", cleaned)


if __name__ == "__main__":
    unittest.main()
