import argparse
import json
import unittest
from unittest.mock import Mock, patch

from benchmarks.rerank_report import calibrate, evaluate
from papermind.rag import ask_reranked
from papermind.rerank import MODELS, calibrated_threshold, rerank, select
from papermind.vector_cli import configure


def item(key, text=None, pid="p", score=1.0, **extra):
    return dict(chunk_id=key, text=text or key, paper_id=pid, version="v1", score=score,
                title="Paper", section="Results", **extra)


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.encoder = Mock()
        self.encoder.name = "minilm"
        self.encoder.revision = "pinned"
        self.llm = Mock()
        self.llm.prompt.side_effect = lambda q, excerpts: q + " ".join(e["text"] for e in excerpts)
        self.llm.count.side_effect = len
        self.llm.generate.return_value = "Cedar uses Adam."
        self.index = Mock()
        self.index.name = "papers"

    def test_scores_are_logits_and_ties_keep_fused_order(self):
        hits = [item("x", "W_O projects output."), item("a"), item("z"), item("b", "W_O   projects output.")]
        self.encoder.score.return_value = [-5., 7., 7.]
        rows = rerank("why", hits, self.encoder)
        self.encoder.score.assert_called_once_with("why", ["W_O projects output.", "a", "z"])
        self.assertEqual([h["chunk_id"] for h in rows], ["a", "z", "x"])
        self.assertEqual(rows[0]["hybrid_rank"], 2)
        self.assertEqual(rows[0]["hybrid_score"], 1.)
        self.assertEqual(hits[1]["score"], 1.)
        self.assertEqual(len(select(rows, threshold=7)), 2)

    def test_invalid_scores_and_limits(self):
        for scores in ([], [float("nan")], [1, 2]):
            self.encoder.score.return_value = scores
            with self.assertRaises(ValueError):
                rerank("why", [item("x")], self.encoder)
        for opts in [dict(limit=21), dict(per_paper=0), dict(threshold=float("nan"))]:
            with self.assertRaises(ValueError):
                select([], **opts)

    def test_paper_diversity_and_backfill(self):
        hits = [item("a"), item("b"), item("c"), item("d", pid="q"), item("e", pid="r")]
        chosen = select(hits, 4, per_paper=1)
        self.assertEqual([h["chunk_id"] for h in chosen], ["a", "d", "e", "b"])
        self.assertEqual(select(hits[:3], 3, per_paper=1), hits[:3])

    @patch("papermind.rerank.hybrid.search")
    def test_parent_citations_and_budget_fallback(self, search):
        parent = item("parent", "Earlier work. Cedar uses Adam.", page_start=4)
        parent.pop("score")
        search.return_value = [
            item("child", "Cedar uses Adam.", parent=parent, parent_id="parent", page_start=5),
            item("sibling", "Earlier work.", parent=parent, parent_id="parent")]
        self.encoder.score.return_value = [-2., -3.]
        result = ask_reranked(None, self.index, self.llm, "Why?", self.encoder,
                              expand=True, budget=256, year=2025)
        search.assert_called_once_with(None, self.index, "Why?", year=2025)
        self.assertEqual(result["context_ids"], ["parent"])
        citation, = result["citations"]
        self.assertEqual((citation["chunk_id"], citation["child_id"], citation["page_start"]),
                         ("parent", "child", 4))
        parent["text"] += "x" * 300
        result = ask_reranked(None, self.index, self.llm, "Why?", self.encoder,
                              expand=True, budget=256)
        self.assertEqual(result["context_ids"], ["child", "sibling"])
        self.assertEqual(result["citations"][0]["page_start"], 5)
        self.assertLessEqual(result["prompt_tokens"], 256)

    @patch("papermind.rerank.hybrid.search")
    def test_budget_backfill_and_abstention(self, search):
        search.return_value = [item("big", "x"*300), item("next", "Cedar uses Adam.")]
        self.encoder.score.return_value = [8., -2.]
        result = ask_reranked(None, self.index, self.llm, "Why?", self.encoder, budget=256, limit=1)
        self.assertEqual(result["context_ids"], ["next"])
        for threshold, reason in [(9, "no_relevant_passages"), (0, "context_budget")]:
            result = ask_reranked(None, self.index, self.llm, "Why?", self.encoder,
                                  budget=256, threshold=threshold)
            self.assertEqual(result["reason"], reason)
        self.llm.generate.assert_called_once()
        search.return_value = []
        self.encoder.score.reset_mock()
        self.assertTrue(ask_reranked(None, self.index, self.llm, "Why?", self.encoder)["abstained"])
        self.encoder.score.assert_not_called()

    def test_calibration_counts_each_paragraph_once(self):
        mapping = {"a": {"gold"}, "b": {"gold"}, "c": {"other"}}
        rows = [dict(hits=[item("a", score=3), item("b", score=2), item("c", score=-1)],
                     gold={"gold", "other"}, mapping=mapping),
                dict(hits=[item("b", score=-3)], gold=set(), mapping=mapping)]
        self.assertEqual(calibrate(rows), -1)
        summary, recall = evaluate(rows, -1)
        self.assertEqual(recall, [1.])
        self.assertEqual(summary["empty_on_unanswerable"]["mean"], 1.)
        self.assertEqual(evaluate(rows, 0)[1], [.5])

    def test_cli_keeps_dense_qa_default(self):
        parser = argparse.ArgumentParser()
        configure(parser.add_subparsers())
        self.assertIsNone(parser.parse_args(["ask", "why"]).reranker)
        args = parser.parse_args(["rerank-search", "why"])
        self.assertEqual((args.reranker, args.limit), ("minilm", 5))

    def test_calibration_is_model_and_revision_specific(self):
        path = Mock()
        repo, revision = MODELS["minilm"]
        profile = dict(repo=repo, revision=revision, threshold=-1.5)
        path.read_text.return_value = json.dumps({"models": {"minilm": profile}})
        self.assertEqual(calibrated_threshold(path, "minilm"), -1.5)
        with self.assertRaises(ValueError):
            calibrated_threshold(path, "bge-base")
        for invalid in [dict(revision="changed"), dict(threshold=None), dict(threshold=True)]:
            path.read_text.return_value = json.dumps({"models": {"minilm": dict(profile, **invalid)}})
            with self.assertRaises(ValueError):
                calibrated_threshold(path, "minilm")

    def test_parent_cannot_change_papers(self):
        parent = item("parent", pid="other")
        with self.assertRaises(ValueError):
            select([item("child", parent_id="parent", parent=parent)], expand=True)
