import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from qdrant_client import QdrantClient

from papermind.chunking import Config
from papermind.embeddings import Encoder, Model
from papermind.passages import build
from papermind.rerank import candidates, select
from papermind.vectors import VectorIndex


class TinyEncoder:
    name = "fixture"
    spec = Model("test/fixture", "abc", 2)

    def __init__(self):
        self.calls = []

    def encode(self, texts, query=False):
        self.calls.append((len(texts), query))
        return [[1., 0.] if "neural" in t else [0., 1.] for t in texts]


class VectorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.encoder = TinyEncoder()
        self.index = VectorIndex(self.client, self.encoder, "parent-child")

    def snapshot(self, name, ids, version="v1"):
        path = self.root / name
        sources = []
        for i in ids:
            meta = dict(paper_id=str(i), version=version, year=2020 + i, source_url=None)
            block = dict(page=2, bbox=[1, 2, 3, 4], type="text",
                         text="neural network" if i == 1 else f"ocean currents {i}")
            node = dict(heading="Methods", blocks=[block], sections=[])
            sources.append((dict(title="Study", blocks=[], sections=[node]), meta))
        with closing(sqlite3.connect(path)) as db, db:
            build(db, sources, Config("parent-child"))
        return path

    def test_batch_incremental_filter_and_context(self):
        path = self.snapshot("first", [1, 2, 3])
        self.assertEqual(self.index.sync(path, 2)["embedded"], 3)
        self.assertEqual(self.index.sync(path)["skipped"], 3)
        self.assertEqual(self.encoder.calls, [(2, False), (1, False)])
        hit = self.index.search("neural", 1)[0]
        self.assertEqual(hit["paper_id"], "1")
        self.assertAlmostEqual(hit["score"], 1)
        self.assertEqual(hit["parent_id"], hit["parent"]["chunk_id"])
        self.assertEqual(hit["embedding_revision"], "abc")
        self.assertEqual(self.encoder.calls[-1], (1, True))
        hits = self.index.search("neural", year=2022, section="Methods", version="v1")
        self.assertEqual([h["paper_id"] for h in hits], ["2"])
        self.assertFalse(self.index.search("neural", section="Abstract"))

    def test_reranked_hybrid_parents_preserve_filtered_source(self):
        path = self.snapshot("hybrid", [1, 2, 3])
        self.index.sync(path)
        encoder = Mock()
        encoder.name = "test"
        encoder.score.side_effect = lambda q, texts: [5. if "3" in text else 1. for text in texts]
        with closing(sqlite3.connect(path)) as db:
            hits = candidates(db, self.index, "neural", encoder, section="Methods")
            chosen = select(hits, limit=2, expand=True)
            self.assertEqual(chosen[0]["paper_id"], "3")
            self.assertEqual(chosen[0]["role"], "parent")
            self.assertEqual(chosen[0]["child_id"], hits[0]["chunk_id"])
            self.assertIn("cosine", chosen[0]["retrieval"])
            filtered = candidates(db, self.index, "neural", encoder, year=2021)
            self.assertEqual([h["paper_id"] for h in filtered], ["1"])
            self.assertEqual(set(filtered[0]["retrieval"]), {"cosine", "bm25"})

    def test_scoped_delete_force_and_prune(self):
        path = self.snapshot("first", [1, 2, 3])
        self.index.sync(path)
        self.assertEqual(self.index.delete("2"), 1)
        self.assertEqual(self.index.delete("2"), 0)
        with self.assertRaises(ValueError):
            self.index.delete("")
        self.assertEqual(self.index.sync(path, paper_id="2")["embedded"], 1)
        self.assertEqual(self.index.sync(path, paper_id="1", force=True)["embedded"], 1)
        self.assertEqual(len(self.index.search("neural")), 3)
        result = self.index.sync(self.snapshot("second", [1, 4]))
        self.assertEqual((result["embedded"], result["skipped"], result["removed"]), (1, 1, 2))
        self.assertFalse(self.index.search("neural", paper_id="3"))

    def test_failure_keeps_old_points_and_resume(self):
        self.index.sync(self.snapshot("first", [1, 2]))
        path = self.snapshot("second", [3, 4])
        original = self.encoder.encode
        self.encoder.encode = Mock(side_effect=[[[0., 1.]], RuntimeError("interrupted")])
        with self.assertRaises(RuntimeError):
            self.index.sync(path, 1)
        self.encoder.encode = original
        self.assertEqual(len(self.index.search("neural")), 3)
        result = self.index.sync(path)
        self.assertEqual((result["embedded"], result["skipped"], result["removed"]), (1, 1, 2))

    def test_revision_change_across_restarts(self):
        store = str(self.root / "qdrant")
        original = self.snapshot("first", [1, 2])
        revised = self.snapshot("second", [1], version="v2")
        with closing(QdrantClient(path=store)) as client:
            VectorIndex(client, self.encoder, "parent-child").sync(original)
        with closing(QdrantClient(path=store)) as client:
            index = VectorIndex(client, self.encoder, "parent-child")
            report = index.sync(revised, paper_id="1")
            self.assertEqual((report["embedded"], report["removed"]), (1, 1))
            self.assertEqual([h["paper_id"] for h in index.search("neural", version="v1")], ["2"])
            self.assertEqual([h["paper_id"] for h in index.search("neural", version="v2")], ["1"])
            with self.assertRaises(ValueError):
                index.sync(revised, paper_id="2")
            self.assertEqual(len(index.search("neural")), 2)

    def test_model_isolation(self):
        self.index.sync(self.snapshot("first", [1]))
        other = TinyEncoder()
        other.spec = Model("test/fixture", "def", 2)
        with self.assertRaises(ValueError):
            VectorIndex(self.client, other, "parent-child").search("neural")

    def test_prefixes_and_token_ceiling(self):
        encoder = Encoder("e5-base")
        encoder.model = Mock(max_seq_length=2)
        encoder.model.tokenizer.return_value = {"input_ids": [[1, 2]]}
        encoder.model.encode.return_value = np.ones((1, 768))
        encoder.encode(["abc"])
        self.assertEqual(encoder.model.encode.call_args.args[0], ["passage: abc"])
        encoder.encode(["abc"], query=True)
        self.assertEqual(encoder.model.encode.call_args.args[0], ["query: abc"])
        encoder.model.tokenizer.return_value = {"input_ids": [[1, 2, 3]]}
        with self.assertRaisesRegex(ValueError, "limit is 2"):
            encoder.encode(["abc"])
