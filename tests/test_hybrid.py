import sqlite3
import unittest
from unittest.mock import Mock

from papermind.chunking import Config
from papermind.hybrid import fuse, search
from papermind.passages import build
from papermind.passages import search as lexical


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        sources = []
        for i in range(3):
            paper = dict(paper_id=str(i), version=f"v{i+1}", year=2022+i, source_url=None)
            block = dict(type="text", text="Attention layers.", page=2, bbox=[1, 2, 3, 4])
            child = dict(heading="Layers", blocks=[block], sections=[])
            parent = dict(heading="Methods", blocks=[], sections=[child])
            sources.append((dict(title="Model", blocks=[], sections=[parent]), paper))
        build(self.db, sources, Config("parent-child"))
        self.index = Mock()

    def test_rrf_dedup_scores_and_ties(self):
        a = dict(chunk_id="a", score=1000)
        b = dict(chunk_id="b", score=2)
        c = dict(chunk_id="c", score=0.4)
        merged = fuse([a, b, b], [c, dict(b, score=0.1)])
        self.assertEqual([r["chunk_id"] for r in merged], ["b", "a", "c"])
        self.assertAlmostEqual(merged[0]["score"], 2/62)
        self.assertEqual(merged[0]["retrieval"]["bm25"], dict(rank=2, score=2))
        self.assertEqual(merged[0]["retrieval"]["cosine"], dict(rank=2, score=0.1))

    def test_filters_precede_candidate_cutoff(self):
        filters = dict(paper_id="2", year=2024, section="Methods", version="v3")
        self.index.search.return_value = []
        hits = search(self.db, self.index, "attention", 1, 1, **filters)
        self.assertEqual(hits[0]["paper_id"], "2")
        self.assertEqual(hits[0]["parent"]["chunk_id"], hits[0]["parent_id"])
        self.index.search.assert_called_once_with("attention", 1, **filters)
        for key, value in dict(paper_id="9", year=1990, section="Unknown", version="v4").items():
            self.assertEqual(search(self.db, self.index, "attention", **{key: value}), [])

    def test_unmatched_keywords_keep_current_dense_only(self):
        current = next(lexical(self.db, "layers"))
        self.index.search.return_value = [dict(current, chunk_id="expired"), current]
        hits = search(self.db, self.index, "transformer")
        self.assertEqual([r["chunk_id"] for r in hits], [current["chunk_id"]])
        self.assertEqual(set(hits[0]["retrieval"]), {"cosine"})

    def test_bad_limits_before_inference(self):
        for options in [dict(limit=6, candidates=5), dict(candidates=101), dict(k=0)]:
            with self.assertRaises(ValueError):
                search(self.db, self.index, "layers", **options)
        self.index.search.assert_not_called()
