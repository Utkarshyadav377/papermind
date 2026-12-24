"""Controlled passage retrieval benchmark with exact evidence labels."""
import argparse
import json
import platform
import sqlite3
import statistics
import time
from contextlib import closing
from pathlib import Path

import numpy
import tiktoken

from papermind.chunking import Config, STRATEGIES, tokenizer
from papermind.passages import build, search

MODELS = ("Cedar", "Birch", "Aspen", "Maple", "Willow", "Elm", "Pine", "Oak")
TASKS = (
    ("Training", "optimizer", "Adam", "gradient clipping and batch scheduling"),
    ("Evaluation", "metric", "recall", "retrieval ranking and corpus coverage"),
    ("Architecture", "encoder", "transformer", "embedding dimensions and attention heads"),
    ("Limitations", "failure", "truncation", "input length and lost context"),
)


def corpus():
    sources, cases = [], []
    for i, name in enumerate(MODELS):
        pid = f"synthetic-{i}"
        paper = dict(paper_id=pid, year=2024, version="v1", source_url=None)
        sections = []
        for j, (heading, key, answer, topic) in enumerate(TASKS):
            evidence = f"The {key} selected for {name} was {answer} variant {i + 1}."
            cases.append((f"{name} {key} {topic.split()[0]}", pid, evidence))
            blocks = []
            for k in range(12):
                other = MODELS[(i + k + 1) % len(MODELS)]
                text = (f"Experiment {k} compares {name} and {other} on {topic}. "
                        f"We report the {key} sensitivity across three settings. "
                        "The same samples are used across configurations to control for noise. "
                        "Held-out observations are evaluated independently of the development set.")
                if k == (3 * i + j) % 12:
                    text += " " + evidence
                blocks.append(dict(page=1 + j * 3 + k // 4, bbox=[10, 30, 300, 100],
                                   text=text, type="text"))
            sections.append(dict(heading=heading, blocks=blocks, sections=[]))
        sources.append((dict(title=f"Study of {name}", blocks=[], sections=sections), paper))
    return sources, cases


def measure(sources, cases, cfg):
    with closing(sqlite3.connect(":memory:")) as db:
        start = time.perf_counter()
        counts = build(db, sources, cfg)
        duration = time.perf_counter() - start
        ranks = []
        contextual = 0
        for query, pid, evidence in cases:
            results = list(search(db, query, 3))
            rank = next((r for r, hit in enumerate(results, 1)
                         if hit["paper_id"] == pid and evidence in hit["text"]), 0)
            ranks.append(rank)
            contextual += any(hit["paper_id"] == pid and evidence in hit.get("parent", hit)["text"]
                              for hit in results)
        return dict(strategy=cfg.strategy, size=cfg.size, overlap=cfg.overlap, **counts,
                    mean_tokens=round(counts["tokens"] / counts["passages"], 2),
                    hit_at_3=sum(bool(r) for r in ranks), context_hit_at_3=contextual,
                    mrr_at_3=round(statistics.mean(1 / r if r else 0 for r in ranks), 4),
                    build_seconds=round(duration, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-dir", type=Path, help="Also save indexes in a new demo directory")
    parser.add_argument("--demo-size", type=int, default=350, help="Demo only, overlap remains 50")
    args = parser.parse_args()
    sources, cases = corpus()
    if args.demo_dir:
        if args.demo_dir.exists():
            parser.error("Choose a new directory to avoid overwriting existing indexes")
        directory = args.demo_dir / "indexes"
        directory.mkdir(parents=True)
        for strategy in STRATEGIES:
            with closing(sqlite3.connect(directory / f"{strategy}.sqlite3")) as db, db:
                build(db, sources, Config(strategy, size=args.demo_size))
    tokenizer("cl100k_base")
    results = [measure(sources, cases, Config(strategy, size, overlap))
               for size, overlap in ((350, 50), (350, 0), (200, 50)) for strategy in STRATEGIES]
    print(json.dumps(dict(workload="synthetic-passages-v1", queries=len(cases),
                          python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                          tiktoken=tiktoken.__version__, numpy=numpy.__version__,
                          results=results), indent=2))


if __name__ == "__main__":
    main()
