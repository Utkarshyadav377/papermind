"""Evaluate dense retrieval with identical passages, relevance labels and queries."""
import argparse
import json
import math
import platform
import sqlite3
import statistics
import tempfile
import time
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

from qdrant_client import QdrantClient

from papermind.chunking import Config
from papermind.embeddings import Encoder, MODELS
from papermind.passages import build, search
from papermind.vectors import VectorIndex
from .chunking import corpus

PARAPHRASES = {
    "optimizer": "How were the parameters of {} updated?",
    "metric": "How was performance measured for {}?",
    "encoder": "What converts inputs into representations in {}?",
    "failure": "What went wrong when using {}?",
}


def score(cases, retrieve):
    ranks, durations = [], []
    for query, pid, evidence in cases:
        start = time.perf_counter()
        hits = list(retrieve(query))
        durations.append((time.perf_counter() - start) * 1000)
        ranks.append(next((i for i, hit in enumerate(hits, 1)
                           if hit["paper_id"] == pid and evidence in hit["text"]), 0))
    return dict(hits_at_3=sum(bool(r) for r in ranks),
                mrr_at_3=round(statistics.mean(1/r if r else 0 for r in ranks), 4),
                median_ms=round(statistics.median(durations), 2),
                p95_ms=round(sorted(durations)[math.ceil(len(durations) * .95) - 1], 2),
                ranks=ranks)


def evaluate(path, name, suites, args):
    with closing(QdrantClient(":memory:")) as client:
        encoder = Encoder(name, args.device)
        encoder.encode(["Warm up the embedding model."], query=True)
        index = VectorIndex(client, encoder, "section-aware")
        start = time.perf_counter()
        counts = index.sync(path, batch_size=args.batch_size)
        seconds = time.perf_counter() - start
        replay = index.sync(path, batch_size=args.batch_size)
        if replay["skipped"] != counts["embedded"] or replay["embedded"] or replay["removed"]:
            raise RuntimeError("Unexpected work on unchanged passages")
        return dict(model=encoder.spec.repo, revision=encoder.spec.revision, dimension=encoder.spec.dimension,
                    indexed=counts["embedded"], replay_skipped=replay["skipped"],
                    index_seconds=round(seconds, 4), passages_per_second=round(counts["embedded"]/seconds, 2),
                    **{k: score(cases, lambda q: index.search(q, 3)) for k, cases in suites.items()})


def query_suites():
    sources, cases = corpus()
    paraphrased = []
    for query, pid, evidence in cases:
        name, topic, _ = query.split()
        paraphrased.append((PARAPHRASES[topic].format(name), pid, evidence))
    return sources, dict(keyword=cases, paraphrased=paraphrased)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=200)
    args = parser.parse_args()
    sources, suites = query_suites()
    cfg = Config(size=args.size)
    report = dict(workload="synthetic-vectors-v1", device=args.device, batch_size=args.batch_size,
                  platform=platform.system(), machine=platform.machine(), python=platform.python_version(),
                  dependencies={k: version(k) for k in ("torch", "qdrant-client", "sentence-transformers")},
                  strategy=cfg.strategy, size=cfg.size, overlap=cfg.overlap, queries_per_suite=len(suites["keyword"]))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "passages.sqlite3"
        with closing(sqlite3.connect(path)) as db, db:
            report["counts"] = build(db, sources, cfg)
            report["bm25"] = {k: score(rows, lambda q: search(db, q, 3)) for k, rows in suites.items()}
        report["results"] = {name: evaluate(path, name, suites, args) for name in args.models}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
