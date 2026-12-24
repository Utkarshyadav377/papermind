import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf as pdf

from papermind.documents import parse_batch
from papermind.parsing import parse_pdf
from papermind.pipeline import connect, records


def research_paper(path):
    with pdf.open() as doc:
        for number in range(1, 4):
            page = doc.new_page(width=600, height=800)

            def line(x, y, text, size=10):
                page.insert_text((x, y), text, fontsize=size)

            line(40, 24, "PaperMind Proceedings")
            line(285, 780, f"Page {number}")
            if number == 1:
                line(130, 85, "A Research Paper on Models", 22)
                line(265, 115, "Abstract", 14)
                line(75, 135, "We study large language models and evaluate their performance across tasks.")
                # Deliberately emit the right column first.
                line(325, 185, "2 Methodology", 14)
                line(325, 215, "2.1 Architecture", 12)
                line(325, 235, "The encoder has three layers.")
                line(325, 260, "2.2 Mathematical Formulation", 12)
                line(325, 290, "E = mc")
                line(40, 185, "1 Introduction", 14)
                line(40, 210, "First column of body text.")
                line(40, 225, "More text in the first column.")
                line(40, 275, "The final sentence in this column.")
            if number == 2:
                line(40, 95, "3 Results", 14)
                line(40, 135, "Table 1: Scores by model.")
                for y in (150, 180, 210):
                    page.draw_line((40, y), (360, y))
                for x in (40, 200, 360):
                    page.draw_line((x, 150), (x, 210))
                line(50, 170, "Model")
                line(220, 170, "Score")
                line(50, 200, "Baseline")
                line(220, 200, "0.72")
                line(40, 300, "Figure 1: Validation curve.")
                line(40, 355, "References", 14)
                line(40, 395, "[1] Author. First paper.")
            if number == 3:
                line(40, 120, "[2] Author. Second paper.")
                line(40, 160, "Appendix A", 14)
                line(40, 190, "Additional experiment details.")
        doc.save(path)


class Parsing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "paper.pdf"

    def test_cli(self):
        research_paper(self.source)
        command = [sys.executable, "-m", "papermind", "--data", str(self.root),
                   "parse", "--pdf", str(self.source)]
        proc = subprocess.run(command, capture_output=True, check=True)
        self.assertEqual(json.loads(proc.stdout)["source"]["pdf_path"], str(self.source))
        self.assertFalse((self.root / "papers.sqlite3").exists())
        self.source.write_bytes(b"invalid")
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_layout(self):
        research_paper(self.source)
        result = parse_pdf(self.source)
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["title"], "A Research Paper on Models")
        self.assertEqual([s["heading"] for s in result["sections"]],
                         ["Abstract", "1 Introduction", "2 Methodology", "3 Results", "Appendix A"])
        intro, method, results = result["sections"][1:4]
        self.assertIn("final sentence", intro["blocks"][-1]["text"])
        self.assertEqual([s["heading"] for s in method["sections"]],
                         ["2.1 Architecture", "2.2 Mathematical Formulation"])
        equation = method["sections"][1]["blocks"][0]
        self.assertEqual(equation["type"], "equation")
        self.assertEqual(equation["spans"][0]["text"], "E = mc")
        self.assertEqual(equation["page"], 1)
        self.assertAlmostEqual(equation["bbox"][0], 325)
        self.assertEqual([b["type"] for b in results["blocks"]], ["caption", "table", "caption"])
        self.assertEqual(results["blocks"][1]["rows"], [["Model", "Score"], ["Baseline", "0.72"]])
        self.assertEqual([b["page"] for b in result["references"]], [2, 3])
        self.assertNotIn("Proceedings", json.dumps(result))
        self.assertNotIn("Page 3", json.dumps(result))

    def test_blank_and_partial(self):
        with pdf.open() as doc:
            doc.new_page()
            doc.save(self.source)
        with self.assertRaisesRegex(ValueError, "OCR"):
            parse_pdf(self.source)
        with pdf.open() as doc:
            doc.new_page().insert_text((55, 125), "Readable page.")
            doc.new_page()
            doc.save(self.root / "partial.pdf")
        result = parse_pdf(self.root / "partial.pdf")
        self.assertIn("Page 2", result["warnings"][0])

    def test_batch_recovers_and_invalidates(self):
        db = connect(self.root)
        self.addCleanup(db.close)
        for version in (1, 2):
            meta = dict(paper_id="2106.09685", version=f"v{version}", title="Metadata title",
                        source_url="https://arxiv.org/abs/2106.09685")
            with db:
                db.execute("""INSERT INTO papers(paper_id, revision, metadata, processing_status, pdf_path)
                              VALUES(?,?,?,'completed',?)""",
                           (meta["paper_id"], version, json.dumps(meta), f"v{version}.pdf"))
        (self.root / "v1.pdf").write_bytes(b"broken")
        research_paper(self.root / "v2.pdf")
        with self.assertLogs(level="ERROR"):
            self.assertEqual(parse_batch(db, self.root), 1)
        bad, good = records(db, True)
        self.assertEqual(bad["parse_status"], "failed")
        self.assertTrue(bad["parse_error"])
        self.assertEqual(bad["processing_status"], "completed")
        output = self.root / good["document_path"]
        old = output.stat().st_mtime_ns
        document = json.loads(output.read_text())
        self.assertEqual(document["source"]["version"], "v2")
        self.assertEqual(document["title"], "Metadata title")
        research_paper(self.root / "v1.pdf")
        self.assertEqual(parse_batch(db, self.root), 0)
        self.assertEqual(output.stat().st_mtime_ns, old)
        with pdf.open() as doc:
            doc.new_page().insert_text((50, 100), "This PDF has been replaced.")
            doc.new_page()
            doc.save(self.root / "v2.pdf")
        self.assertEqual(parse_batch(db, self.root), 0)
        self.assertEqual(next(records(db))["parse_status"], "needs_review")
        self.assertIn("replaced", output.read_text())
