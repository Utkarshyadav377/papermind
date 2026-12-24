"""Sequential warm, uncached evaluation of six retrieval configurations."""
import argparse
import json
import random
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

from qdrant_client import QdrantClient
from papermind import hybrid, passages, rag, rerank, rewrite
from papermind.chunking import Config
from papermind.embeddings import Encoder
from papermind.vectors import VectorIndex
from .eval_data import corpus, entries
from .qasper import order, write

METHODS = ("bm25", "dense", "hybrid", "reranked", "rewritten", "optimized")
CONFIG = Config(size=160, overlap=20)


class Stream:
    def __init__(self):
        self.prompt = self.generated = 0
        self.first = None

    def put(self, tensor):
        if not self.prompt:
            self.prompt = tensor.numel()
        else:
            if self.first is None:
                self.first = time.perf_counter()
            self.generated += tensor.numel()

    def end(self):
        pass


def retrieve(db, index, encoder, method, question):
    query = rewrite.clean(question) if method in ("rewritten", "optimized") else question
    if method == "bm25":
        return list(passages.search(db, query, 5))
    if method == "dense":
        return index.search(query, 5)
    hits = hybrid.search(db, index, query)
    if method == "hybrid":
        return hits[:5]
    scorer = rerank.rerank_with_titles if method == "optimized" else rerank.rerank
    return rerank.select(scorer(query, hits, encoder))


def pid(hit):
    return f"{hit['paper_id']}#p{hit['section_index']}"


def generate(llm, question, hits, retrieved):
    start = time.perf_counter()
    stream = Stream()
    context, excerpts = [], []
    for hit in hits:
        item = dict(id=len(context)+1, title=hit["title"], section=hit["section"], text=hit["text"])
        if llm.count(llm.prompt(question, excerpts + [item])) <= 4096:
            context.append(hit)
            excerpts.append(item)
    raw = llm.generate(llm.prompt(question, excerpts), streamer=stream) if context else "UNKNOWN"
    answer = rag.validate(raw, context)
    seconds = time.perf_counter() - start + retrieved
    return dict(seconds=seconds, retrieval_s=retrieved, ttft=stream.first-start+retrieved if stream.first else None,
                input_tokens=stream.prompt, output_tokens=stream.generated, cache_hit=False,
                hits=[pid(h) for h in hits], context=[dict(id=pid(h), text=h["text"]) for h in context],
                raw=raw, citations=[dict(id=pid(context[c["id"]-1]), quote=c["quote"])
                                    for c in answer["citations"]],
                answer=answer["answer"], abstained=answer["abstained"], reason=answer.get("reason"))


def tasks(cases):
    rng = random.Random(2026)
    cases = cases.copy()
    rng.shuffle(cases)
    for case in cases:
        methods = list(METHODS)
        rng.shuffle(methods)
        for method in methods:
            yield case, method


def stage(folder, cases, run_id, search=None, llm=None):
    ranking = search is not None
    for i, (case, method) in enumerate(tasks(cases), 1):
        path = folder / f"{case['id']}-{method}.json"
        source = folder / "hits" / path.name
        target = source if ranking else path
        identity = dict(method=method, id=case["id"], run_id=run_id)
        if target.exists():
            old = json.loads(target.read_text())
            if any(old[k] != v for k, v in identity.items()):
                raise ValueError("Incompatible checkpoint. Use a fresh output directory.")
            continue
        if not ranking:
            data = json.loads(source.read_text())
            if any(data[k] != v for k, v in identity.items()):
                raise ValueError("Incompatible retrieval checkpoint")
        start = time.perf_counter()
        try:
            if ranking:
                hits = retrieve(*search, method, case["question"])
                result = dict(seconds=time.perf_counter()-start, hits=hits)
            elif "error" in data:
                result = data
            else:
                result = generate(llm, case["question"], data["hits"], data["seconds"])
        except (RuntimeError, ValueError, OSError) as exc:
            result = dict(error=str(exc), seconds=time.perf_counter()-start + (0 if ranking else data["seconds"]))
            print(case["id"], method, exc, flush=True)
        write(target, {**result, **identity})
        if i % 30 == 0:
            print("retrieve" if ranking else "generate", i, flush=True)


def run(folder, split, device, action):
    sources = list(corpus(split))
    cases = entries(split, sources)
    folder = folder / split
    (folder / "hits").mkdir(parents=True, exist_ok=True)
    snapshot = folder / "passages.db"
    encoder = rerank.CrossEncoder("minilm", device)
    indexer = Encoder("bge-small", device)
    settings = dict(device=device, split=split, dense=indexer.spec.revision, reranker=encoder.revision,
                    generator=rag.REVISION, dataset=order(json.dumps(cases)), version=3)
    run_id = order(json.dumps(settings, sort_keys=True))
    warmup = "What does the proposed model do?"
    if action == "generate":
        if json.loads((folder/"run.json").read_text())["run_id"] != run_id:
            raise ValueError("Mismatched retrieval run")
        llm = rag.LocalGenerator(device)
        llm.generate(llm.prompt(warmup, []), streamer=Stream())
        stage(folder, cases, run_id, llm=llm)
        return
    if (folder/"run.json").exists() and json.loads((folder/"run.json").read_text())["run_id"] != run_id:
        raise ValueError("Use a fresh output folder")
    with closing(sqlite3.connect(snapshot)) as db, closing(QdrantClient(":memory:")) as client:
        index = VectorIndex(client, indexer, CONFIG.strategy)
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='chunks'").fetchone():
            start = time.perf_counter()
            with db:
                counts = passages.build(db, sources, CONFIG)
            write(folder/"build.json", dict(counts, seconds=time.perf_counter()-start))
        start = time.perf_counter()
        sync = index.sync(snapshot, batch_size=24)
        if not (folder/"run.json").exists():
            write(folder/"run.json", dict(settings, run_id=run_id, sync=sync, indexing_s=time.perf_counter()-start))
        retrieve(db, index, encoder, "optimized", warmup)
        stage(folder, cases, run_id, search=(db, index, encoder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/eval/staged"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--stage", choices=["retrieve", "generate"])
    args = parser.parse_args()
    if args.stage:
        run(args.folder, args.split, args.device, args.stage)
    else:
        for action in ("retrieve", "generate"):
            subprocess.run([sys.executable, "-m", "benchmarks.eval_run", *sys.argv[1:], "--stage", action],
                           check=True)
