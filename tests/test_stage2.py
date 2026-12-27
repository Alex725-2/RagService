import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from app.config import Config
from app.extraction import InvalidDocument, Segment, extract, markdown, split
from app.storage import Storage
from app.vectors import UpstreamError, Vectors


class IndexingTests(unittest.TestCase):
    def test_collection_name_reserved(self):
        for name in ("rag_test", "mlpricepredictor_rag_../rag_test"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                Config(Path("."), collection=name)

    def test_missing_published_collection_is_not_recreated(self):
        vectors = Vectors(Config(Path(".")))
        with patch.object(vectors, "qdrant", side_effect=UpstreamError("qdrant", 404)) as api:
            with self.assertRaisesRegex(UpstreamError, "qdrant_collection_missing"):
                vectors.ensure("owner", allow_create=False)
            api.assert_called_once_with("GET")

    def test_search_removes_revisions_hidden_while_query_was_running(self):
        vectors = Vectors(Config(Path(".")))
        old = str(uuid4())
        point = {"id": str(uuid4()), "score": .8, "payload": {
            "revision_id": old, "document_id": str(uuid4()), "text": "test", "title": "test",
        }}
        with (patch.object(vectors, "embed", return_value=[[1]]),
              patch.object(vectors, "qdrant", return_value={"points": [point]}),
              patch.object(Storage, "active_revisions", side_effect=[{old}, set()])):
            self.assertEqual([], vectors.search("test", Storage.__new__(Storage)))

    def test_does_not_adopt_unmanaged_originals(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            originals = root / "originals"
            originals.mkdir()
            existing = originals / "existing.txt"
            existing.write_bytes(b"preserve")
            with self.assertRaises(ValueError):
                Storage(root)
            self.assertEqual(b"preserve", existing.read_bytes())

    def test_chunks_preserve_offsets_overlap_and_page(self):
        chunks = split([Segment("aaaa bbbb cccc dddd eeee", page=2, position=100)], 3, 1)
        self.assertEqual(["aaaa bbbb cccc", "cccc dddd eeee"], [chunk.text for chunk in chunks])
        self.assertEqual([100, 110], [chunk.position for chunk in chunks])
        self.assertEqual([2, 2], [chunk.page for chunk in chunks])

    def test_markdown_sections_ignore_fenced_content(self):
        fence = chr(96) * 3
        text = f"# Root\n{fence}\n# Not a heading\n{fence}\n## Child\nFacts\n"
        self.assertEqual(["Root", "Root / Child"], [item.section for item in markdown(text)])

    def test_pdf_child_has_real_subprocess_timeout(self):
        real_run = subprocess.run

        def immediate_timeout(*args, **kwargs):
            kwargs["timeout"] = 0
            return real_run(*args, **kwargs)

        with patch("app.extraction.subprocess.run", side_effect=immediate_timeout) as call:
            with self.assertRaisesRegex(InvalidDocument, "PDF extraction failed"):
                extract(Path("unused.pdf").resolve(), "application/pdf")
            self.assertNotIn("RAG_INTERNAL_TOKEN", call.call_args.kwargs["env"])
