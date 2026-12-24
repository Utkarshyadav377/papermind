"""Paired stress test of retrieval on synthetic noise added to QASPER questions."""
import argparse
import json
import random
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from qdrant_client import QdrantClient
from papermind.embeddings import Encoder
from papermind.passages import build
from papermind.rerank import CrossEncoder, candidates
from papermind.rewrite import clean
from papermind.vectors import VectorIndex
from . import qasper as qa


def perturb(question, qid):
    rng = random.Random(qid)
    words = list(re.finditer(r"\b[a-z]{5,}\b", question))
    words = [w for w in words if len(set(w.group()[1:-1])) > 1]
    kind = rng.choice(["filler", "typo", "both"]) if words else "filler"
    if kind != "filler":
        word = rng.choice(words)
        i = rng.randrange(word.start()+1, word.end()-2)
        if question[i] == question[i+1]:
            i = next(j for j in range(word.start()+1, word.end()-2) if question[j] != question[j+1])
        question = question[:i] + question[i+1] + question[i] + question[i+2:]
    if kind != "typo":
        prefix = rng.choice(["hey could you please tell me ", "I am wondering ",
                             "can u help me understand ", "please explain to me "])
        question = prefix + question + " thanks!"
    return kind, question


def measure(root, split, dense, encoder, device):
    papers = qa.load(root, split)
    rows = []
    folder = root / "query-rewrite-v1" / device / split
    folder.mkdir(parents=True, exist_ok=True)
    for pid, q in qa.select(papers, split):
        if q["negative"]:
            continue
        kind, noisy = perturb(q["question"], q["qid"])
        queries = dict(original=q["question"], noisy=noisy, rewritten=clean(noisy))
        key = qa.order(json.dumps([q["qid"], queries, dense.spec.revision, encoder.revision]))
        path = folder / (key + ".json")
        if not path.exists():
            doc, _ = qa.prepare(papers[pid])
            items, mapping = qa.chunks(pid, papers[pid])
            row = dict(kind=kind, changed=queries["rewritten"] != noisy, passages=len(items))
            with tempfile.TemporaryDirectory() as tmp, closing(QdrantClient(":memory:")) as client:
                snapshot = Path(tmp) / "snapshot.db"
                with closing(sqlite3.connect(snapshot)) as db:
                    with db:
                        build(db, [(doc, items[0])], qa.CONFIG)
                    index = VectorIndex(client, dense, qa.CONFIG.strategy)
                    index.sync(snapshot, batch_size=32)
                    scores = {}
                    for label, query in queries.items():
                        if query not in scores:
                            hits = candidates(db, index, query, encoder)[:5]
                            result = qa.retrieval(hits, q["gold"], mapping)
                            scores[query] = dict(recall5=result["recall5"], mrr5=result["mrr10"])
                        row[label] = scores[query]
            qa.write(path, row)
        rows.append(json.loads(path.read_text()))
        if len(rows) % 50 == 0:
            print(split, len(rows), flush=True)
    return dict(passages=sum(r["passages"] for r in rows), all=summarize(rows),
                groups={k: summarize([r for r in rows if r["kind"] == k])
                        for k in ("filler", "typo", "both")})


def summarize(rows):
    out = dict(n=len(rows), changed=sum(r["changed"] for r in rows))
    for label in ("original", "noisy", "rewritten"):
        out[label] = {m: qa.estimate([r[label][m] for r in rows]) for m in ("recall5", "mrr5")}
    delta = [r["rewritten"]["recall5"] - r["noisy"]["recall5"] for r in rows]
    out.update(delta=qa.estimate(delta), improved=sum(x > 0 for x in delta),
               regressed=sum(x < 0 for x in delta))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=qa.ROOT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dense = Encoder("bge-small", args.device)
    encoder = CrossEncoder("minilm", args.device)
    report = dict(device=args.device, embedding=dense.spec.revision, reranker=encoder.revision,
                  splits={s: measure(args.root, s, dense, encoder, args.device) for s in qa.QUOTAS})
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
