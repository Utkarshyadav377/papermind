"""Compare BM25, BGE-small and RRF on matched, paper-scoped QASPER queries."""
import argparse
import json
import sqlite3
from pathlib import Path

from papermind.hybrid import fuse
from . import qasper as qa

DEPTH, LIMIT, K = 30, 20, 60
DENSE = "bge-small"
BASELINES = ("bm25", DENSE)


def metrics(hits, gold, mapping):
    scores = qa.retrieval(hits, gold, mapping)
    covered = set()
    for hit in hits[:LIMIT]:
        covered.update(mapping[hit["chunk_id"]] & gold)
    return dict(scores, recall20=len(covered) / len(gold))


def report(root, split):
    papers = qa.load(root, split)
    cases = qa.select(papers, split)
    scores = {name: [] for name in (*BASELINES, "hybrid")}
    passages = 0
    devices = set()
    for pid, case in cases:
        _, mapping = qa.chunks(pid, papers[pid])
        passages += len(mapping)
        rankings = {}
        for name in BASELINES:
            row = qa.ranked(root, split, name, pid, case, depth=DEPTH)
            qa.verify_ranking(row, case, mapping)
            hits = row["hits"]
            if len(hits) > DEPTH or (name == DENSE and len(hits) != min(DEPTH, len(mapping))):
                raise ValueError(f"Wrong candidate depth for {pid} ({name})")
            if name == DENSE:
                devices.add(row["device"])
            rankings[name] = hits
        if case["negative"]:
            continue
        rankings["hybrid"] = fuse(rankings["bm25"], rankings[DENSE], LIMIT, K)
        for name, hits in rankings.items():
            scores[name].append(metrics(hits, case["gold"], mapping))
    if len(devices) != 1:
        raise ValueError("Expected one dense device per split")
    summary = {name: {key: qa.estimate([r[key] for r in rows]) for key in rows[0]}
               for name, rows in scores.items()}
    paired = {}
    for name in BASELINES:
        pairs = list(zip(scores["hybrid"], scores[name], strict=True))
        paired[name] = {key: qa.estimate([a[key] - b[key] for a, b in pairs])
                        for key in ("recall5", "recall10", "recall20")}
    return dict(split=split, papers=len(cases), passages=passages, answerable=len(scores[DENSE]),
                device=devices.pop(), scores=summary, hybrid_minus_baseline=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=qa.ROOT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.report_only:
        for name in BASELINES:
            for split in qa.QUOTAS:
                qa.rank(args.root, split, name, args.device, depth=DEPTH)
    result = dict(model=qa.MODELS[DENSE].repo, revision=qa.MODELS[DENSE].revision,
                  sqlite=sqlite3.sqlite_version, candidates=DEPTH, limit=LIMIT, k=K,
                  splits=[report(args.root, split) for split in qa.QUOTAS])
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
