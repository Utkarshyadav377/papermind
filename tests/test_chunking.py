import json
import sqlite3
import tempfile
import unittest
from argparse import Namespace
from contextlib import closing
from pathlib import Path

from papermind.chunking import Config, STRATEGIES, passages, tokenizer, windows
from papermind.passages import build, index, search
from papermind.pipeline import connect


PAPER = dict(paper_id="2106.09685", year=2021, version="v2", source_url="https://arxiv.org/abs/2106.09685")


def block(text, page=1):
    return dict(type="text", page=page, bbox=[10, 20, 400, 80], text=text)


def document(text):
    node = dict(heading="Architecture", blocks=[block(text, 4), block("Final adapter weights.", 5)], sections=[])
    return dict(title="Adapters", blocks=[], source=PAPER, references=[block("Excluded bibliography")],
                sections=[dict(heading="Methods", blocks=[block("Methods overview.")], sections=[node])])


class ChunkTests(unittest.TestCase):
    def test_limits_and_coverage(self):
        text = "梯度 ∇L = α · Δθ. 🧬 <|endoftext|>\nA second sentence! " * 16
        for name in STRATEGIES:
            with self.subTest(name=name):
                cfg = Config(name, 32, 6, 32)
                doc = document(text)
                chunks = list(passages(doc, PAPER, cfg))
                self.assertEqual(chunks, list(passages(doc, PAPER, cfg)))
                covered = set()
                for item in chunks:
                    self.assertNotIn("bibliography", item["text"])
                    self.assertNotIn("\ufffd", item["text"])
                    if item["role"] != "parent":
                        self.assertLessEqual(len(tokenizer(cfg.encoding).encode_ordinary(item["text"])), 32)
                        for loc in item["locations"]:
                            if loc["page"] == 4:
                                self.assertEqual(item["section_path"], ["Methods", "Architecture"])
                                covered.update(range(loc["start"], loc["end"]))
                self.assertEqual(covered, set(range(len(text))))

    def test_recursive_sentence_overlap(self):
        text = "First sentence. Second sentence. Third sentence. Fourth sentence. Last sentence."
        cfg = Config("recursive", 10, 5)
        spans = list(windows(text, cfg, cfg.strategy, cfg.size, cfg.overlap))
        self.assertGreater(len(spans), 1)
        for start, end in spans:
            self.assertTrue(text[start:end].strip()[0].isupper())
            self.assertTrue(text[start:end].strip().endswith("."))

    def test_fixed_overlap(self):
        cfg = Config("fixed")
        text = " token" * 800
        spans = list(windows(text, cfg, cfg.strategy, cfg.size, cfg.overlap))
        self.assertEqual([(a // 6, b // 6) for a, b in spans], [(0, 350), (300, 650), (600, 800)])
        for args in [(100, 100, 200), (351, 50, 350), (50, -1, 350)]:
            with self.assertRaises(ValueError):
                Config("fixed", *args)

    def test_lexical_topic_break(self):
        text = "Neural network training. Neural network gradients. Ocean waves."
        spans = list(windows(text, Config("semantic"), "semantic", 350, 0))
        self.assertEqual(len(spans), 2)
        self.assertEqual(text[spans[1][0]:], "Ocean waves.")

    def test_search_parent_and_pages(self):
        with closing(sqlite3.connect(":memory:")) as db:
            build(db, [(document("Neural network layers. " * 18), PAPER)], Config("parent-child", 36, 5))
            result = next(search(db, 'weights " OR *', 1))
            self.assertEqual(result["role"], "child")
            self.assertIn(result["text"], result["parent"]["text"])
            self.assertEqual(result["parent_id"], result["parent"]["chunk_id"])
            self.assertEqual(result["page_end"], 5)
            self.assertEqual(result["year"], 2021)
            self.assertEqual(list(search(db, "bibliography")), [])
        result = list(passages(document("Network."), PAPER, Config()))[-1]
        self.assertEqual((result["page_start"], result["page_end"]), (4, 5))

    def test_managed_snapshot_and_failed_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "paper.json"
            source.write_text(json.dumps(document("Photonic networks.")))
            with closing(connect(root)) as db, db:
                db.execute("""INSERT INTO papers(paper_id,revision,metadata,processing_status)
                           VALUES(?,2,?,'completed')""", (PAPER["paper_id"], json.dumps(PAPER)))
                db.execute("""INSERT INTO documents(paper_id,revision,status,document_path)
                           VALUES(?,2,'completed','paper.json')""", (PAPER["paper_id"],))
            args = Namespace(strategy="section-aware", size=350, overlap=50, model_limit=350,
                             encoding="cl100k_base", data=root, document=None)
            path = root / "indexes" / "test.sqlite3"
            self.assertEqual(index(args, path)["documents"], 1)
            previous = path.read_bytes()
            source.write_text("invalid")
            with self.assertRaises(ValueError):
                index(args, path)
            self.assertEqual(path.read_bytes(), previous)
