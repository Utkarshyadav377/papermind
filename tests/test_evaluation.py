import json
import math
import statistics
import unittest
from collections import Counter
from unittest.mock import Mock

from benchmarks.eval_data import PAPERS, ROOT, COUNTS, entries
from benchmarks.eval_review import check
from benchmarks.eval_report import audit_label, evaluate, fingerprint, latency, retrieval, system
from benchmarks.eval_run import METHODS, Stream, tasks
from papermind.rerank import rerank_with_titles


class EvaluationTests(unittest.TestCase):
    def test_dataset_is_complete_and_disjoint_without_downloading_papers(self):
        self.assertEqual(len(set(PAPERS.values())), 20)
        previous = set()
        for split in ("dev", "test"):
            aliases = "abcdefghij" if split == "dev" else "klmnopqrst"
            section = dict(heading="Title", blocks=[dict(text="paragraph")])
            sources = [(dict(title=key, sections=[section]*110), dict(paper_id=PAPERS[key]))
                       for key in aliases]
            rows = entries(split, sources)
            self.assertEqual(Counter(x["category"] for x in rows), COUNTS)
            self.assertEqual(len(rows), 100)
            self.assertEqual(len({r["id"] for r in rows}), 100)
            for row in rows:
                self.assertNotIn(row["question"], previous)
                previous.add(row["question"])
                self.assertEqual(row["review_status"], "pending_human_review")
                self.assertEqual(row["expected_citations"], [s["id"] for s in row["supporting_passages"]])
            self.assertEqual(len(set((r["id"], m) for r, m in tasks(rows))), 600)

    def test_rank_credit_and_missing_evidence(self):
        self.assertIsNone(retrieval([], []))
        scores = retrieval(["x", "a", "a", "b"], ["a", "b"], 3)
        self.assertEqual(scores["recall"], .5)
        self.assertAlmostEqual(scores["precision"], 1/3)
        self.assertEqual(scores["mrr"], .5)
        self.assertEqual(scores["hit_rate"], 1)
        self.assertAlmostEqual(scores["ndcg"], 1/math.log2(3)/(1+1/math.log2(3)))
        self.assertEqual(retrieval([], ["a"])["ndcg"], 0)
        self.assertEqual(retrieval(["a", "b"], ["a", "b"])["ndcg"], 1)

    def test_abstentions_and_empty_denominators(self):
        row = dict(hits=[], abstained=True, reason="unverified_answer")
        pos = dict(expected_citations=["id"])
        neg = dict(expected_citations=[])
        scores = evaluate([(pos, row), (neg, row)], {}, 5)
        self.assertIsNone(scores["generation"]["faithfulness"])
        self.assertEqual(scores["generation"]["false_abstentions"], 1)
        self.assertEqual(scores["generation"]["answer_correctness"], 0)
        self.assertEqual(scores["generation"]["abstention_accuracy"], .5)
        self.assertEqual(scores["generation"]["explicit_unknown_on_negative"], 0)
        self.assertIsNone(evaluate([(neg, row)], {}, 5)["retrieval"]["recall"])

    def test_claim_level_measures_are_distinct(self):
        case = dict(id="q", question="Why?", reference_answer="Reason", expected_citations=["a"])
        row = dict(hits=["a"], answer="Reason", citations=[dict(id="a")], abstained=False)
        label = dict(claims=3, supported=2, cited_claims=1, valid_citations=1, relevant=1, correct=0)
        key = fingerprint(case, row)
        gen = evaluate([(case, row)], {key: label}, 5)["generation"]
        self.assertAlmostEqual(gen["faithfulness"], 2/3, places=5)
        self.assertAlmostEqual(gen["citation_completeness"], 1/3, places=5)
        self.assertEqual(gen["citation_precision"], 1)
        self.assertEqual(gen["answer_relevance"], 1)
        self.assertEqual(gen["answer_correctness"], 0)
        self.assertNotEqual(key, fingerprint(case, dict(row, answer="Changed")))
        with self.assertRaises(ValueError):
            audit_label(dict(label, supported=4), 1)

    def test_system_metrics(self):
        rows = [dict(seconds=.8, retrieval_s=.05, ttft=.3, input_tokens=12, output_tokens=3, cache_hit=False),
                dict(seconds=.2, error="failed")]
        result = system(rows, hourly_usd=3.6)
        self.assertEqual(result["latency"]["mean_ms"], 500)
        self.assertEqual(result["error_rate"], .5)
        self.assertEqual(result["serial_rps"], 2)
        self.assertEqual(result["estimated_compute_usd_per_request"], .0005)
        self.assertEqual(latency(range(1, 101))["p99_ms"], 99000)
        stream = Stream()
        tensor = Mock()
        tensor.numel.side_effect = [10, 1, 1]
        stream.put(tensor)
        self.assertIsNone(stream.first)
        stream.put(tensor)
        first = stream.first
        stream.put(tensor)
        self.assertEqual((stream.first, stream.prompt, stream.generated), (first, 10, 2))

    def test_reviews_require_matching_content_and_individual_decisions(self):
        rows = [dict(id="a", fingerprint="one"), dict(id="b", fingerprint="two")]
        approval = dict(id="a", reviewer="tester", fingerprint="one", decision="approved")
        self.assertEqual(check(rows, [approval])["pending"], 1)
        for invalid in [[approval, approval], [dict(approval, fingerprint="old")],
                        [dict(approval, reviewer="")], [dict(approval, decision="revise", notes="")]]:
            with self.assertRaises(ValueError):
                check(rows, invalid)

    def test_rerank_never_cites_a_title_as_body(self):
        encoder = Mock()
        encoder.name = "fixture"
        encoder.score.return_value = [3.]
        hit = dict(title="Title", chunk_id="a", text="Original", score=.1)
        result = rerank_with_titles("q", [hit], encoder)
        encoder.score.assert_called_once_with("q", ["Title\nOriginal"])
        self.assertEqual(result[0]["text"], "Original")
        self.assertEqual(hit["score"], .1)

    def test_published_comparison_recomputes_from_anonymous_observations(self):
        report = json.loads((ROOT/"results.json").read_text())
        audit = json.loads((ROOT/"answer_audit.json").read_text())
        rows = [json.loads(line) for line in (ROOT/"observations.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 600)
        self.assertEqual(len({(r["method"], r["id"]) for r in rows}), 600)
        for method in METHODS:
            cases = [r for r in rows if r["method"] == method]
            self.assertEqual(len(cases), 100)
            metrics = report["methods"][method]
            ranks = [retrieval(r["hits"], r["expected"]) for r in cases if r["expected"]]
            self.assertEqual(len(ranks), 85)
            for key, value in metrics["retrieval"].items():
                self.assertAlmostEqual(statistics.mean(r[key] for r in ranks), value, places=5)
            counts = Counter()
            for row in cases:
                if row["audit_id"]:
                    counts.update(audit[row["audit_id"]])
            self.assertAlmostEqual(counts["supported"]/counts["claims"],
                                   metrics["generation"]["faithfulness"], places=5)
            p95 = sorted(r["elapsed_ms"] for r in cases)[94]
            self.assertAlmostEqual(p95, metrics["system"]["latency"]["p95_ms"], delta=.006)
