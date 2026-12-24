"""Small end-to-end benchmark for cited QA and insufficient-evidence behavior."""
import argparse
import json
import platform
import sqlite3
import statistics
import tempfile
import time
from contextlib import closing
from pathlib import Path

from qdrant_client import QdrantClient

from papermind.chunking import Config
from papermind.embeddings import Encoder
from papermind.passages import build
from papermind.rag import GENERATOR, MIN_SCORE, REVISION, LocalGenerator, ask, focus, normalize
from papermind.vectors import VectorIndex
from .chunking import corpus

# The answer key is only passed to the evaluator, never to retrieval or generation.
QUESTIONS = [
    ("Which optimizer was selected for Cedar?", "Adam variant 1", "synthetic-0"),
    ("Which metric was selected for Birch?", "recall variant 2", "synthetic-1"),
    ("Which encoder was selected for Aspen?", "transformer variant 3", "synthetic-2"),
    ("Which failure was selected for Maple?", "truncation variant 4", "synthetic-3"),
    ("What optimizer did Willow select?", "Adam variant 5", "synthetic-4"),
    ("What evaluation metric did Elm select?", "recall variant 6", "synthetic-5"),
    ("What encoder did Pine select?", "transformer variant 7", "synthetic-6"),
    ("What was the failure selected for Oak?", "truncation variant 8", "synthetic-7"),
    ("How much did Cedar cost to train in US dollars?", None, None),
    ("What GPU model was used to train Willow?", None, None),
    ("Who was the lead author of the Birch study?", None, None),
    ("What was the exact learning rate used for Pine?", None, None),
]


def evaluate(index, generator, passages):
    rows = []
    for question, expected, paper in QUESTIONS:
        start = time.perf_counter()
        result = ask(index, generator, question)
        seconds = time.perf_counter() - start
        citations = result["citations"]
        row = dict(question=question, expected=expected, expected_paper=paper,
                   answer=result["answer"], abstained=result["abstained"],
                   reason=result.get("reason"), context_count=result["context_count"],
                   seconds=round(seconds, 3),
                   evidence=[{k: c[k] for k in ("paper_id", "chunk_id", "quote")} for c in citations])
        if expected:
            target = expected.casefold()
            row["context_match"] = any(pid == paper and target in text.casefold()
                                       for pid, text in (passages[key] for key in result["context_ids"]))
            row["prompt_match"] = any(pid == paper and target in focus(text, question).casefold()
                                      for pid, text in (passages[key] for key in result["context_ids"]))
            row["answer_match"] = not result["abstained"] and target in normalize(result["answer"]).casefold()
            row["citation_match"] = any(c["paper_id"] == paper and target in c["quote"].casefold()
                                        for c in citations)
        rows.append(row)
    supported = [row for row in rows if row["expected"]]
    missing = [row for row in rows if not row["expected"]]
    return dict(answerable=len(supported), unanswerable=len(missing),
                context_matches=sum(r["context_match"] for r in supported),
                prompt_matches=sum(r["prompt_match"] for r in supported),
                answer_matches=sum(r["answer_match"] for r in supported),
                citation_matches=sum(r["citation_match"] for r in supported),
                supported_matches=sum(r["answer_match"] and r["citation_match"] for r in supported),
                false_abstentions=sum(r["abstained"] for r in supported),
                correct_abstentions=sum(r["reason"] in ("no_relevant_passages", "insufficient_evidence")
                                        for r in missing),
                validation_rejections=sum(r["abstained"] and r["reason"] not in
                                          ("no_relevant_passages", "insufficient_evidence") for r in rows),
                median_seconds=round(statistics.median(r["seconds"] for r in rows), 3), cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    sources, _ = corpus()
    with tempfile.TemporaryDirectory() as tmp, closing(QdrantClient(":memory:")) as client:
        path = Path(tmp) / "chunks.sqlite3"
        with closing(sqlite3.connect(path)) as db, db:
            counts = build(db, sources, Config(size=200))
            passages = {key: (pid, text) for key, pid, text in db.execute(
                "SELECT id, json_extract(payload, '$.paper_id'), json_extract(payload, '$.text') FROM chunks")}
        encoder = Encoder("bge-small", args.device)
        index = VectorIndex(client, encoder, "section-aware")
        index.sync(path, batch_size=8)
        generator = LocalGenerator(args.device)
        generator.generate(generator.prompt("Warm up", []))
        report = dict(workload="synthetic-rag-v1", counts=counts, device=args.device,
                      machine=platform.machine(), python=platform.python_version(),
                      encoder=encoder.spec.repo, encoder_revision=encoder.spec.revision,
                      generator=GENERATOR, generator_revision=REVISION, limit=5,
                      min_score=MIN_SCORE, size=200, overlap=50, **evaluate(index, generator, passages))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
