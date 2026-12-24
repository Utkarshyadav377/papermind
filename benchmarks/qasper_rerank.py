"""Score the Phase 6 candidate pools, calibrate on dev and compare on test."""
import argparse
import json
import time
from pathlib import Path

from papermind.hybrid import fuse
from papermind.rerank import CrossEncoder, MODELS, rerank
from . import qasper as qa
from .qasper_hybrid import BASELINES, DEPTH, LIMIT, K


def cases(root, split):
    papers = qa.load(root, split)
    for pid, q in qa.select(papers, split):
        _, mapping = qa.chunks(pid, papers[pid])
        rows = [qa.ranked(root, split, name, pid, q, depth=DEPTH) for name in BASELINES]
        for row in rows:
            qa.verify_ranking(row, q, mapping)
        if len(rows[1]["hits"]) != min(len(mapping), DEPTH):
            raise ValueError("Incomplete dense candidates")
        hits = fuse(rows[0]["hits"], rows[1]["hits"], LIMIT, K)
        yield q, mapping, hits


def checkpoint(root, split, name, device, q, hits):
    key = qa.order(json.dumps([q["qid"], q["question"], MODELS[name], device,
                               [(h["chunk_id"], h["text"]) for h in hits]]))
    return root / "rerank-v1" / name / device / split / (key + ".json")


def run(root, name, device):
    encoder = CrossEncoder(name, device)
    warm = False
    for split in qa.QUOTAS:
        for n, (q, _, hits) in enumerate(cases(root, split), 1):
            path = checkpoint(root, split, name, device, q, hits)
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if not warm:
                encoder.score(q["question"], [hits[0]["text"]])
                warm = True
            start = time.perf_counter()
            ranked = rerank(q["question"], hits, encoder)
            elapsed = time.perf_counter() - start
            qa.write(path, dict(seconds=elapsed, hits=[
                dict(chunk_id=h["chunk_id"], score=h["score"]) for h in ranked]))
            if n % 50 == 0:
                print(name, split, n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=qa.ROOT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    args = parser.parse_args()
    for name in args.models:
        run(args.root, name, args.device)
