"""Compare rank fusion against both constituent retrievers on the same snapshot."""
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from qdrant_client import QdrantClient

from papermind.chunking import Config
from papermind.embeddings import Encoder
from papermind.hybrid import search as hybrid
from papermind.passages import build, search
from papermind.vectors import VectorIndex
from .vectors import query_suites, score


def main():
    sources, suites = query_suites()
    encoder = Encoder("bge-small", "cpu")
    cfg = Config(size=200)
    with tempfile.TemporaryDirectory() as tmp, closing(QdrantClient(":memory:")) as client:
        path = Path(tmp) / "snapshot.sqlite3"
        with closing(sqlite3.connect(path)) as db:
            with db:
                counts = build(db, sources, cfg)
            index = VectorIndex(client, encoder, cfg.strategy)
            index.sync(path, batch_size=8)
            report = dict(workload="synthetic-vectors-v1", counts=counts, model=encoder.spec.repo,
                          revision=encoder.spec.revision, size=cfg.size, overlap=cfg.overlap,
                          candidates=20, k=60, device="cpu", queries_per_suite=len(suites["keyword"]))
            retrievers = {
                "bm25": lambda q: search(db, q, 3),
                "cosine": lambda q: index.search(q, 3),
                "hybrid": lambda q: hybrid(db, index, q, 3, report["candidates"], report["k"]),
            }
            for method, retrieve in retrievers.items():
                list(retrieve("warm up"))
                report[method] = {name: score(cases, retrieve) for name, cases in suites.items()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
