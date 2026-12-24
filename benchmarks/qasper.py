"""Paper-scoped QA evaluation on the official QASPER v0.3 splits."""
import argparse
import hashlib
import json
import math
import re
import sqlite3
import statistics
import string
import tarfile
import time
import urllib.request
from collections import Counter
from contextlib import closing
from pathlib import Path

from papermind.chunking import Config, passages
from papermind.rag import normalize
from papermind.embeddings import MODELS
from papermind.passages import build, search

ARCHIVES = {
    "dev": ("train-dev", "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a"),
    "test": ("test", "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72"),
}
QUOTAS = {"dev": (155, 45), "test": (245, 55)}
ROOT = Path("data/qasper")
CONFIG = Config(size=150, overlap=25)


def download(root):
    """Fetch only the pinned QASPER releases. Never unpack or run archive scripts."""
    root.mkdir(parents=True, exist_ok=True)
    for name, digest in ARCHIVES.values():
        path = root / (name + ".tgz")
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected existing archive {path}")
            continue
        release = "test-and-evaluator" if name == "test" else "train-dev"
        url = f"https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-{release}-v0.3.tgz"
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read(32 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected download checksum for {name}")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)


def load(root, split):
    name, expected = ARCHIVES[split]
    path = root / (name + ".tgz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected archive checksum for {path}")
    with tarfile.open(path) as archive:
        return json.load(archive.extractfile(f"qasper-{split}-v0.3.json"))


def order(value):
    return hashlib.sha256(("papermind-qasper-v1:" + value).encode()).hexdigest()


def reference(answer):
    if answer["yes_no"] is not None:
        return "yes" if answer["yes_no"] else "no"
    return answer["free_form_answer"] or " ".join(answer["extractive_spans"])


def prepare(paper):
    sections, texts = [], []
    for section in paper["full_text"]:
        paragraphs = [normalize(p) for p in section["paragraphs"] if p.strip()]
        if not paragraphs:
            continue
        blocks = [dict(text=p, type="text", page=None, bbox=None) for p in paragraphs]
        sections.append(dict(heading=section["section_name"] or "Untitled", blocks=blocks, sections=[]))
        texts.append(paragraphs)
    return dict(title=paper["title"], sections=sections, blocks=[]), texts


def candidates(paper, texts):
    known = {text for section in texts for text in section}
    for q in paper["qas"]:
        answers = [a["answer"] for a in q["answers"]]
        if not answers or not q["question"].strip():
            continue
        negative = all(a["unanswerable"] for a in answers)
        if not negative and any(a["unanswerable"] for a in answers):
            continue
        gold = {normalize(e) for a in answers for e in a["evidence"]} & known
        refs = [reference(a) for a in answers if reference(a).strip()]
        if not negative and (not gold or not refs):
            continue
        yield dict(qid=q["question_id"], question=q["question"].strip(),
                   annotations=len(answers), negative=negative, gold=gold, refs=refs)


def select(papers, split):
    pool = []
    for pid, paper in papers.items():
        _, texts = prepare(paper)
        if texts:
            pool.extend((pid, q) for q in candidates(paper, texts))
    used = set()
    chosen = []
    positives, negatives = QUOTAS[split]
    for negative, target in ((True, negatives), (False, positives)):
        if not target:
            continue
        options = [(pid, q) for pid, q in pool if q["negative"] == negative]
        options.sort(key=lambda x: (-x[1]["annotations"], order(x[1]["qid"])))
        count = 0
        for pid, q in options:
            if pid in used:
                continue
            used.add(pid)
            chosen.append((pid, q))
            count += 1
            if count == target:
                break
        if count != target:
            raise ValueError(f"Insufficient eligible papers for {split}, negative={negative}: {count}")
    return sorted(chosen, key=lambda x: order(x[0]))


def chunks(pid, paper):
    doc, texts = prepare(paper)
    meta = dict(paper_id=pid, version="qasper-v0.3", year=None, source_url=None)
    items = list(passages(doc, meta, CONFIG))
    mapping = {x["chunk_id"]: {texts[x["section_index"]][loc["block"]] for loc in x["locations"]}
               for x in items}
    return items, mapping


def words(text):
    clean = text.casefold().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def f1(predicted, target):
    a, b = words(predicted), words(target)
    common = sum((Counter(a) & Counter(b)).values())
    return 2 * common / (len(a) + len(b)) if common else 0.0


def retrieval(hits, gold, mapping):
    # Count each annotated paragraph once even if overlapping chunks retrieve it twice.
    ranks, seen = [], set()
    for rank, hit in enumerate(hits[:10], 1):
        new = (mapping[hit["chunk_id"]] & gold) - seen
        ranks.extend([rank] * len(new))
        seen.update(new)
    relevant = [bool(mapping[h["chunk_id"]] & gold) for h in hits[:10]]
    ideal = min(10, sum(bool(p & gold) for p in mapping.values()))
    dcg = sum(1 / math.log2(r + 2) for r, ok in enumerate(relevant) if ok)
    return dict(recall5=sum(r <= 5 for r in ranks) / len(gold), recall10=len(seen) / len(gold),
                precision5=sum(relevant[:5]) / 5, mrr10=1 / min(ranks) if ranks else 0.,
                ndcg10=dcg / sum(1 / math.log2(r + 2) for r in range(ideal)) if ideal else 0.)


def inspect(root):
    ids = set()
    for split in QUOTAS:
        papers = load(root, split)
        cases = select(papers, split)
        selected = {pid for pid, _ in cases}
        if selected & ids:
            raise ValueError("Paper overlap between splits")
        ids.update(selected)
        print(split, len(cases), sum(q["negative"] for _, q in cases),
              Counter(q["annotations"] for _, q in cases), flush=True)
        counts = [len(chunks(pid, papers[pid])[0]) for pid, _ in cases]
        print(sum(counts), min(counts), max(counts), flush=True)


def lexical(root, split, *, depth=10):
    """Use the Phase 3 BM25 implementation on the same per-paper passage IDs."""
    papers = load(root, split)
    folder = rank_cache(root, depth) / "bm25" / split
    folder.mkdir(parents=True, exist_ok=True)
    for pid, q in select(papers, split):
        doc, _ = prepare(papers[pid])
        items, mapping = chunks(pid, papers[pid])
        with closing(sqlite3.connect(":memory:")) as db:
            start = time.perf_counter()
            build(db, [(doc, items[0])], CONFIG)
            indexed = time.perf_counter() - start
            start = time.perf_counter()
            hits = list(search(db, q["question"], depth))
            elapsed = time.perf_counter() - start
        row = dict(pid=pid, qid=q["qid"], device="cpu", revision=sqlite3.sqlite_version,
                   annotations=q["annotations"], negative=q["negative"], passages=len(items),
                   index_s=indexed, search_s=elapsed, hits=hits)
        if not q["negative"]:
            row.update(retrieval(hits, q["gold"], mapping))
        write(folder / (order(q["qid"]) + ".json"), row)


def rank_cache(root, depth):
    return root / ("ranks-v1" if depth == 10 else f"ranks-v1-top{depth}")


def rank(root, split, name, device, *, depth=10):
    if name == "bm25":
        return lexical(root, split, depth=depth)
    import uuid
    from qdrant_client import QdrantClient, models
    from papermind.embeddings import Encoder
    from papermind.vectors import VectorIndex

    # The large multilingual encoder exceeds the practical memory budget
    # of an 8 GB Mac at full precision. Keep the same passages and weights.
    half = name == "bge-m3" and device == "mps"
    batch_size = 12 if half else 32
    profile = "fp16-b12" if half else "default-b32"
    encoder = Encoder(name, "cpu" if half else device)
    if half:
        encoder.model.half().to(device)
    papers = load(root, split)
    cases = select(papers, split)
    folder = rank_cache(root, depth) / name / split
    folder.mkdir(parents=True, exist_ok=True)
    for n, (pid, q) in enumerate(cases, 1):
        out = folder / (order(q["qid"]) + ".json")
        if out.exists():
            old = json.loads(out.read_text())
            if (old["revision"] == encoder.spec.revision and old["device"] == device
                    and old.get("profile", "default-b32") == profile):
                continue
        items, mapping = chunks(pid, papers[pid])
        with closing(QdrantClient(":memory:")) as client:
            index = VectorIndex(client, encoder, CONFIG.strategy)
            index.ensure(create=True)
            start = time.perf_counter()
            for offset in range(0, len(items), batch_size):
                batch = items[offset:offset+batch_size]
                vectors = encoder.encode([item["text"] for item in batch])
                points = [models.PointStruct(id=str(uuid.UUID(item["chunk_id"][:32])),
                                             payload=item, vector=v)
                          for item, v in zip(batch, vectors, strict=True)]
                client.upsert(index.name, points, wait=True)
            indexed = time.perf_counter() - start
            start = time.perf_counter()
            hits = index.search(q["question"], depth)
            elapsed = time.perf_counter() - start
        row = dict(pid=pid, qid=q["qid"], device=device, profile=profile, revision=encoder.spec.revision,
                   annotations=q["annotations"], negative=q["negative"], passages=len(items),
                   index_s=indexed, search_s=elapsed, hits=hits)
        if not q["negative"]:
            row.update(retrieval(hits, q["gold"], mapping))
        write(out, row)
        if n % 25 == 0:
            print(name, split, n, flush=True)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


class Replay:
    """Expose the previously ranked candidates to the unchanged Phase 5 prompt."""
    def __init__(self, hits):
        self.hits = hits
        self.name = "qasper-bge-small"

    def search(self, query, limit):
        return self.hits[:limit]


def grade(result, case):
    row = dict(abstained=result["abstained"], reason=result.get("reason"),
               output=result["answer"], citations=result["citations"])
    if case["negative"]:
        row["correct_abstention"] = row["abstained"] and row["reason"] in (
            "insufficient_evidence", "no_relevant_passages")
        row["unsupported_answer"] = not row["abstained"]
    else:
        scores = [f1(result["answer"], ref) for ref in case["refs"]]
        row["token_f1"] = 0.0 if row["abstained"] else max(scores)
        row["exact_match"] = not row["abstained"] and any(
            words(result["answer"]) == words(r) for r in case["refs"])
        if not row["abstained"]:
            row["gold_quote"] = bool(row["citations"]) and all(
                any(normalize(c["quote"]) in paragraph for paragraph in case["gold"])
                for c in row["citations"])
    return row


def ranked(root, split, name, pid, case, *, depth=10):
    path = rank_cache(root, depth) / name / split / (order(case["qid"]) + ".json")
    row = json.loads(path.read_text())
    revision = sqlite3.sqlite_version if name == "bm25" else MODELS[name].revision
    if (row["pid"], row["qid"], row["revision"]) != (pid, case["qid"], revision):
        raise ValueError(f"Inconsistent result {path}")
    return row


def generate(root, split, device):
    from papermind.rag import LocalGenerator, REVISION, ask
    cases = select(load(root, split), split)
    folder = root / "qa-v1" / split
    folder.mkdir(parents=True, exist_ok=True)
    generator = LocalGenerator(device)
    generator.generate(generator.prompt("Warm up", []))
    for n, (pid, q) in enumerate(cases, 1):
        row = ranked(root, split, "bge-small", pid, q)
        out = folder / (order(q["qid"]) + ".json")
        key = order(json.dumps([REVISION, device, row["revision"], row["hits"]], sort_keys=True))
        if out.exists() and json.loads(out.read_text())["key"] == key:
            continue
        start = time.perf_counter()
        answer = ask(Replay(row["hits"]), generator, q["question"])
        elapsed = time.perf_counter() - start
        write(out, dict(key=key, pid=pid, qid=q["qid"], device=device, revision=REVISION,
                        generation_s=elapsed, **grade(answer, q)))
        if n % 25 == 0:
            print("qa", split, n, flush=True)


def estimate(values):
    if not values:
        return None
    import numpy as np
    mean = statistics.mean(values)
    n = len(values)
    if all(type(v) is bool for v in values):
        z = 1.96
        denominator = 1 + z*z/n
        center = (mean + z*z/(2*n))/denominator
        delta = z * math.sqrt(mean*(1-mean)/n + z*z/(4*n*n)) / denominator
        bounds = [max(0, center-delta), min(1, center+delta)]
    else:
        samples = np.random.default_rng(2026).choice(values, (2000, n)).mean(axis=1)
        bounds = np.quantile(samples, [.025, .975]).tolist()
    return dict(n=n, mean=round(mean, 5), ci95=[round(v, 5) for v in bounds])


def latency(rows, field):
    values = sorted(r[field] * 1000 for r in rows)
    return dict(median_ms=round(statistics.median(values), 2),
                p95_ms=round(values[math.ceil(len(values)*.95)-1], 2))


def verify_ranking(row, case, mapping):
    """Reject stale passage sets and arithmetic errors before pooling results."""
    ids = [hit["chunk_id"] for hit in row["hits"]]
    if (row["passages"] != len(mapping) or row["negative"] != case["negative"]
            or len(set(ids)) != len(ids) or not set(ids) <= mapping.keys()):
        raise ValueError("Inconsistent ranking checkpoint")
    if not case["negative"]:
        scores = retrieval(row["hits"], case["gold"], mapping)
        if any(not math.isclose(row[k], v) for k, v in scores.items()):
            raise ValueError("Cached retrieval scores disagree with annotated paragraphs")


def verify_citations(row, hits):
    if row["abstained"] == bool(row["citations"]):
        raise ValueError("Unexpected citation count for answer status")
    for citation in row["citations"]:
        if not any(citation["chunk_id"] == hit["chunk_id"] and
                   normalize(citation["quote"]) in normalize(hit["text"]) for hit in hits[:5]):
            raise ValueError("Citation missing from top-five retrieval results")


def report(root, split, names, qa):
    from papermind.rag import REVISION
    papers = load(root, split)
    cases = select(papers, split)
    mappings = {pid: chunks(pid, papers[pid])[1] for pid, _ in cases}
    info = dict(split=split, papers=len(cases), negative=sum(q["negative"] for _, q in cases),
                unique_question_texts=len({q["question"] for _, q in cases}),
                answerable=sum(not q["negative"] for _, q in cases),
                multiple_annotations=sum(q["annotations"] > 1 for _, q in cases),
                selection_digest=order(json.dumps([(pid, q["qid"]) for pid, q in cases])),
                retrieval={})
    baseline = None
    for name in names:
        rows = [ranked(root, split, name, pid, q) for pid, q in cases]
        for row, (pid, question) in zip(rows, cases, strict=True):
            verify_ranking(row, question, mappings[pid])
        profiles = {r.get("profile", "sqlite" if name == "bm25" else "default-b32") for r in rows}
        if len(profiles) != 1:
            raise ValueError("Cannot combine different inference profiles")
        if len({row["device"] for row in rows}) != 1:
            raise ValueError("Cannot combine different devices in a timing report")
        count = sum(r["passages"] for r in rows)
        if count != info.setdefault("passages", count):
            raise ValueError("Passage counts differ between models")
        metrics = {k: estimate([r[k] for r in rows if k in r])
                   for k in ("recall5", "recall10", "precision5", "mrr10", "ndcg10")}
        recall = [r["recall5"] for r in rows if "recall5" in r]
        if baseline is None:
            baseline = recall
            info["reference_model"] = name
        else:
            metrics["paired_recall5_delta"] = estimate([x-y for x, y in zip(recall, baseline, strict=True)])
        info["retrieval"][name] = dict(profile=profiles.pop(), revision=rows[0]["revision"], device=rows[0]["device"],
                                       **metrics, **latency(rows, "search_s"))
    if qa:
        rows = []
        for pid, q in cases:
            path = root / "qa-v1" / split / (order(q["qid"]) + ".json")
            row = json.loads(path.read_text())
            ranking = ranked(root, split, "bge-small", pid, q)
            key = order(json.dumps([REVISION, row["device"], ranking["revision"], ranking["hits"]], sort_keys=True))
            if row["key"] != key or row["pid"] != pid or row["qid"] != q["qid"]:
                raise ValueError(f"Stale answer {path}")
            verify_citations(row, ranking["hits"])
            row["retrieval_status"] = ("negative" if q["negative"] else
                                       "evidence_hit" if ranking["recall5"] else "evidence_miss")
            row["pipeline_s"] = row["generation_s"] + ranking["search_s"]
            if q["negative"]:
                row["withheld_on_negative"] = row["abstained"]
            else:
                row["false_abstention"] = row["abstained"]
                if not row["abstained"]:
                    row["answered_token_f1"] = row["token_f1"]
            rows.append(row)
        fields = ("token_f1", "answered_token_f1", "exact_match", "gold_quote",
                  "false_abstention", "withheld_on_negative", "correct_abstention", "unsupported_answer")
        info["qa"] = dict(generator_revision=REVISION, device=rows[0]["device"],
                          answered=sum(not r["abstained"] for r in rows),
                          outcomes_by_retrieval={
                              group: dict(Counter(r["reason"] or "answer" for r in rows
                                                  if r["retrieval_status"] == group))
                              for group in ("negative", "evidence_hit", "evidence_miss")},
                          answers_on_positive=sum(not r["abstained"] for r in rows if "token_f1" in r),
                          reasons=dict(Counter(r["reason"] for r in rows if r["abstained"])),
                          **{k: estimate([r[k] for r in rows if k in r]) for k in fields},
                          estimated_pipeline_latency=latency(rows, "pipeline_s"),
                          **latency(rows, "generation_s"))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "inspect", "rank", "ask", "report"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--models", nargs="+", choices=["bm25", *MODELS], default=["bge-small"])
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    parser.add_argument("--split", choices=list(QUOTAS) + ["both"], default="both")
    parser.add_argument("--with-qa", action="store_true")
    args = parser.parse_args()
    splits = list(QUOTAS) if args.split == "both" else [args.split]
    if args.action == "download":
        download(args.root)
    elif args.action == "inspect":
        inspect(args.root)
    elif args.action == "rank":
        for name in args.models:
            for split in splits:
                rank(args.root, split, name, args.device)
    elif args.action == "ask":
        for split in splits:
            generate(args.root, split, args.device)
    else:
        print(json.dumps([report(args.root, s, args.models, args.with_qa) for s in splits], indent=2))


if __name__ == "__main__":
    main()
