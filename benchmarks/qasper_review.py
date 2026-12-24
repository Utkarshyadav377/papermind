"""Inspect returned answers locally and tally a separate qualitative review."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .qasper import ROOT, estimate, load, order, select


def review_cases(root, split):
    papers = load(root, split)
    for i, (pid, case) in enumerate(select(papers, split)):
        path = root / "qa-v1" / split / (order(case["qid"]) + ".json")
        row = json.loads(path.read_text())
        if pid != row["pid"] or case["qid"] != row["qid"]:
            raise ValueError(f"Answer identity mismatch at {i}")
        if row["abstained"]:
            continue
        details = dict(question=case["question"], answer=row["output"],
                       quotes=[citation["quote"] for citation in row["citations"]],
                       references=case["refs"] if not case["negative"] else [])
        identity = order(json.dumps([pid, case["qid"], details], sort_keys=True))
        yield dict(position=i, fingerprint=identity, **details)


def tally(cases, labels):
    if not cases or {c["fingerprint"] for c in cases} != set(labels):
        raise ValueError("Review needs exactly one label for each returned answer in this run")
    if set(labels.values()) - {"correct", "partial", "miss", "unsupported"}:
        raise ValueError("Invalid review label")
    return dict(counts=dict(Counter(labels.values())),
                supported=estimate([v != "unsupported" for v in labels.values()]),
                correct=estimate([v == "correct" for v in labels.values()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    cases = list(review_cases(args.root, args.split))
    if args.labels:
        labels = json.loads(args.labels.read_text())[args.split]
        print(json.dumps(tally(cases, labels), indent=2))
    else:
        for case in cases:
            print(json.dumps(case, ensure_ascii=False))


if __name__ == "__main__":
    main()
