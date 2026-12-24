"""Fit one logit threshold per model on development data and evaluate it on test."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from papermind.rerank import MODELS
from . import qasper as qa
from .qasper_rerank import cases, checkpoint


def calibrate(rows):
    """Highest score cutoff retaining 95% of unfiltered dev macro Recall@5."""
    gains = defaultdict(float)
    for row in rows:
        if not row["gold"]:
            continue
        seen = set()
        for h in row["hits"][:5]:
            relevant = row["mapping"][h["chunk_id"]] & row["gold"]
            gains[h["score"]] += len(relevant - seen) / len(row["gold"])
            seen.update(relevant)
    total = sum(gains.values())
    if not total:
        raise ValueError("No development evidence to calibrate")
    retained = 0
    for threshold in sorted(gains, reverse=True):
        retained += gains[threshold]
        if retained >= total * .95:
            return threshold


def evaluate(rows, threshold=None):
    scores, negatives = [], []
    for row in rows:
        hits = [h for h in row["hits"][:5] if threshold is None or h["score"] >= threshold]
        if not row["gold"]:
            negatives.append(not hits)
            continue
        mapping = row["mapping"]
        gold = row["gold"]
        result = qa.retrieval(hits, gold, mapping)
        result["mrr5"] = result["mrr10"]
        result["hit5"] = bool(result["recall5"])
        scores.append(result)
    summary = {key: qa.estimate([s[key] for s in scores])
               for key in ("recall5", "precision5", "mrr5", "hit5")}
    summary["empty_on_unanswerable"] = qa.estimate(negatives)
    return summary, [s["recall5"] for s in scores]


def report(root, names, device):
    result = dict(device=device, candidates=20, limit=5, dev_recall_retention=0.95, models={}, splits={})
    for split in ("dev", "test"):
        rows = {name: [] for name in ["hybrid", *names]}
        for q, mapping, hits in cases(root, split):
            gold = set() if q["negative"] else q["gold"]
            rows["hybrid"].append(dict(gold=gold, mapping=mapping, hits=hits))
            for name in names:
                data = json.loads(checkpoint(root, split, name, device, q, hits).read_text())
                ranked = data["hits"]
                unique = {}
                for h in hits:
                    key = " ".join(h["text"].split())
                    if key:
                        unique.setdefault(key, h["chunk_id"])
                if (sorted(h["chunk_id"] for h in ranked) != sorted(unique.values())
                        or any(not math.isfinite(h["score"]) for h in ranked)
                        or sorted(ranked, key=lambda h: -h["score"]) != ranked):
                    raise ValueError("Invalid reranking checkpoint")
                rows[name].append(dict(gold=gold, mapping=mapping, **data))
        baseline, reference = evaluate(rows["hybrid"])
        summary = result["splits"][split] = dict(hybrid=baseline)
        for name in names:
            if split == "dev":
                repo, revision = MODELS[name]
                result["models"][name] = dict(repo=repo, revision=revision, threshold=calibrate(rows[name]))
            metrics = summary[name] = dict(latency=qa.latency(rows[name], "seconds"))
            for key, threshold in (("raw", None), ("filtered", result["models"][name]["threshold"])):
                values, recall = evaluate(rows[name], threshold)
                values["delta_recall5"] = qa.estimate([a-b for a, b in zip(recall, reference, strict=True)])
                metrics[key] = values
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=qa.ROOT)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(report(args.root, args.models, args.device), indent=2, allow_nan=False)+"\n")
