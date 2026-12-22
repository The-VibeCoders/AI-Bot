import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import chromadb

from app.core.database import ChromaMemoryDB
from app.services.pdf_service import ingest_pdf


def _make_temp_db(tmpdir: str) -> ChromaMemoryDB:
    db = ChromaMemoryDB.__new__(ChromaMemoryDB)
    db.db_path = tmpdir
    db.client = chromadb.PersistentClient(path=tmpdir)
    db.collection = db.client.get_or_create_collection(
        name="doremon_memories",
        metadata={"hnsw:space": "cosine"},
    )
    return db


class TestPdfIngestNoDuplicates(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="doremon_pdf_test_")
        self.db = _make_temp_db(self.tmpdir)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_remember_batch_does_not_write_immediately(self):
        rec = self.db.remember(
            role="system_document",
            content="chunk 1",
            user_id="u1",
            session_id="s1",
            batch=True,
            precomputed_vector=[0.1] * 4,
        )
        self.assertIsNotNone(rec)
        self.assertEqual(self.db.collection.count(), 0)

        self.db.batch_save([rec], user_id="u1", session_id="s1")
        self.assertEqual(self.db.collection.count(), 1)
        stored = self.db.collection.get()
        self.assertEqual(stored["ids"], [rec["id"]])

    def test_remember_non_batch_writes_immediately(self):
        self.db.remember(
            role="user",
            content="hello",
            user_id="u1",
            session_id="s1",
            batch=False,
            precomputed_vector=[0.2] * 4,
        )
        self.assertEqual(self.db.collection.count(), 1)

    def test_ingest_pdf_inserts_each_chunk_once(self):
        pdf_path = os.path.join(self.tmpdir, "sample.pdf")
        with open(pdf_path, "wb") as f:
            f.write(b"%PDF-1.4")

        fake_page = MagicMock()
        fake_page.extract_text.return_value = "A" * 1200  # 2 chunks (1000 + 400 overlap)
        fake_reader = MagicMock()
        fake_reader.pages = [fake_page]

        with (
            patch("app.services.pdf_service.PdfReader", return_value=fake_reader),
            patch("app.core.database._embed", return_value=[0.3] * 4),
        ):
            msg = ingest_pdf(pdf_path, self.db, user_id="u1", session_id="s1")

        self.assertIn("2 chunks", msg)
        self.assertEqual(self.db.collection.count(), 2)


if __name__ == "__main__":
    unittest.main()
