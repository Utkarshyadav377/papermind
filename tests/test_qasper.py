import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import qasper as evaluation


def example(qid, negative=False, evidence="A result."):
    answer = dict(unanswerable=negative, free_form_answer="result", yes_no=None,
                  extractive_spans=[], evidence=[] if negative else [evidence])
    return dict(question_id=qid, question="What happened?", answers=[{"answer": answer}])


def article(*questions):
    return dict(title="Test", full_text=[dict(section_name="Results", paragraphs=["A result.", "More text."])],
                qas=list(questions))


class QasperTest(unittest.TestCase):
    def test_archive_rejects_unknown_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.tgz"
            path.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "checksum"):
                evaluation.load(Path(tmp), "test")

    def test_only_consensus_with_available_evidence(self):
        conflict = example("x")
        conflict["answers"].extend(example("n", True)["answers"])
        paper = article(conflict, example("bad", evidence="Table image"), example("ok"), example("n", True))
        _, texts = evaluation.prepare(paper)
        cases = list(evaluation.candidates(paper, texts))
        self.assertEqual([q["qid"] for q in cases], ["ok", "n"])
        self.assertEqual(cases[0]["gold"], {"A result."})
        self.assertEqual(cases[1]["gold"], set())

    @patch.dict(evaluation.QUOTAS, {"fixture": (1, 1)})
    def test_selection_is_stable_and_distinct(self):
        papers = {"p1": article(example("a"), example("b", True)), "p2": article(example("c"))}
        first = evaluation.select(papers, "fixture")
        self.assertEqual(first, evaluation.select(dict(reversed(list(papers.items()))), "fixture"))
        self.assertEqual({pid for pid, _ in first}, {"p1", "p2"})
        self.assertEqual({q["qid"] for _, q in first}, {"b", "c"})
        with self.assertRaises(ValueError):
            evaluation.select({"p1": papers["p1"]}, "fixture")

    def test_paragraph_provenance_and_no_answers_in_context(self):
        paper = article(example("q"))
        paper["qas"][0]["answers"][0]["answer"]["free_form_answer"] = "secret label"
        items, mapping = evaluation.chunks("paper", paper)
        self.assertEqual(mapping[items[0]["chunk_id"]], {"A result.", "More text."})
        self.assertNotIn("secret label", items[0]["text"])
        self.assertIsNone(items[0]["page_start"])

    def test_metrics_avoid_repeated_paragraph_recall_credit(self):
        mapping = {0: {"a"}, 1: {"b"}, 2: {"b"}, 3: {"c"}, 4: {"d"}, 5: {"e"}}
        metrics = evaluation.retrieval([{"chunk_id": i} for i in range(6)], {"b", "e"}, mapping)
        self.assertEqual(metrics["recall5"], .5)
        self.assertEqual(metrics["recall10"], 1)
        self.assertEqual(metrics["mrr10"], .5)
        self.assertEqual(metrics["precision5"], .4)
        self.assertTrue(0 < metrics["ndcg10"] < 1)

    def test_rejection_is_not_a_correct_abstention(self):
        result = dict(abstained=True, answer="No evidence", reason="unverified_answer", citations=[])
        grade = evaluation.grade(result, {"negative": True})
        self.assertFalse(grade["correct_abstention"])
        self.assertFalse(grade["unsupported_answer"])
        result["reason"] = "insufficient_evidence"
        self.assertTrue(evaluation.grade(result, {"negative": True})["correct_abstention"])

    def test_score_against_multiple_references(self):
        question = dict(negative=False, refs=["other", "the result"], gold={"A result."})
        result = dict(abstained=False, answer="Result.", citations=[{"quote": "A result."}])
        scores = evaluation.grade(result, question)
        self.assertTrue(scores["gold_quote"])
        self.assertTrue(scores["exact_match"])
        self.assertEqual(scores["token_f1"], 1)
        result.update(abstained=True, citations=[])
        withheld = evaluation.grade(result, question)
        self.assertEqual(withheld["token_f1"], 0)
        self.assertNotIn("gold_quote", withheld)

    def test_estimates_are_reproducible_and_keep_denominators(self):
        self.assertIsNone(evaluation.estimate([]))
        interval = evaluation.estimate([True] * 4)
        self.assertEqual(interval["n"], 4)
        self.assertAlmostEqual(interval["ci95"][0], .51, places=2)
        self.assertEqual(evaluation.estimate([.2, .1, .7]), evaluation.estimate([.2, .1, .7]))

class ReviewTests(unittest.TestCase):
    def test_tally_rejects_incomplete_or_changed_outputs(self):
        from benchmarks.qasper_review import tally
        cases = [{"fingerprint": "a"}, {"fingerprint": "b"}]
        for labels in [{"a": "miss"}, {"a": "correct", "old": "miss"}, {"a": "invalid", "b": "correct"}]:
            with self.assertRaises(ValueError):
                tally(cases, labels)
        counts = tally(cases, {"a": "correct", "b": "miss"})
        self.assertEqual(counts["correct"]["mean"], .5)
        self.assertEqual(counts["supported"]["mean"], 1)

    def test_citation_must_come_from_top_five(self):
        hits = [dict(chunk_id=i, text="Evidence sentence.") for i in range(6)]
        answer = dict(abstained=False, citations=[dict(chunk_id=5, quote="Evidence sentence.")])
        with self.assertRaises(ValueError):
            evaluation.verify_citations(answer, hits)
        answer["citations"][0]["chunk_id"] = 3
        evaluation.verify_citations(answer, hits)
        answer["citations"][0]["quote"] = "Invented"
        with self.assertRaises(ValueError):
            evaluation.verify_citations(answer, hits)

    def test_recompute_cached_scores_before_reporting(self):
        case = dict(negative=False, gold={"evidence"})
        mapping = {"first": {"evidence"}}
        row = dict(hits=[{"chunk_id": "first"}], negative=False, passages=1)
        row.update(evaluation.retrieval(row["hits"], case["gold"], mapping))
        evaluation.verify_ranking(row, case, mapping)
        row["recall5"] = 0
        with self.assertRaises(ValueError):
            evaluation.verify_ranking(row, case, mapping)
