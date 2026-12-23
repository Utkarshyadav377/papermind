import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from benchmarks.__main__ import benchmark
from papermind.metrics import snapshot
from papermind.pipeline import connect


class MetricsTests(unittest.TestCase):
    def test_status_denominators(self):
        with tempfile.TemporaryDirectory() as tmp, closing(connect(Path(tmp))) as db:
            empty = snapshot(db)
            self.assertIsNone(empty["download_success_fraction"])
            self.assertIsNone(empty["clean_parse_fraction"])
            states = ["completed"] * 4 + ["metadata_only", "failed", "downloading"]
            for i, state in enumerate(states):
                db.execute("""INSERT INTO papers (paper_id,revision,metadata,processing_status,attempts)
                              VALUES(?,?,'{}',?,?)""", (str(i // 2), i % 2 + 1, state, int(i != 4)))
            for i, status in enumerate(["completed", "needs_review", "failed"]):
                db.execute("INSERT INTO documents (paper_id,revision,status) VALUES(?,?,?)",
                           (str(i // 2), i % 2 + 1, status))
            counts = snapshot(db)
            self.assertEqual(counts["unique_papers"], 4)
            self.assertEqual(counts["additional_revisions"], 3)
            self.assertEqual(counts["download_jobs"], 6)
            self.assertEqual(counts["download_success_fraction"], .8)
            self.assertEqual(counts["parse_status"]["pending"], 1)
            self.assertEqual(counts["clean_parse_fraction"], 1 / 3)

    def test_replay_and_refresh(self):
        report = benchmark(101, 2, 1)
        self.assertEqual(report["stored_revisions_after_replay"], 101)
        self.assertEqual(report["quality"]["matched_headings"], 6)
        self.assertEqual(report["quality"]["predicted_headings"], 6)
        self.assertEqual(report["quality"]["pages"], 6)
        self.assertEqual(report["quality"]["documents_with_warnings"], 0)
        self.assertEqual(report["changed_per_trial"], 1)
        self.assertGreater(report["full_pages_per_second"], 0)
