"""Create a private, offline review worksheet and validate returned human decisions."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .eval_data import corpus, entries
from .qasper import order


def pending():
    rows = []
    for split in ("dev", "test"):
        for item in entries(split, list(corpus(split))):
            digest = order(json.dumps(item, sort_keys=True))
            rows.append(dict(item, fingerprint=digest))
    return rows


def check(rows, reviews):
    by_id = {row["id"]: row["fingerprint"] for row in rows}
    seen = set()
    counts = Counter()
    for review in reviews:
        key = review["id"]
        status = review["decision"]
        if (key in seen or key not in by_id or review["fingerprint"] != by_id[key]
                or status not in ("approved", "revise") or not review["reviewer"].strip()
                or (status == "revise" and not review["notes"].strip())):
            raise ValueError(f"Invalid, duplicate or stale review for {key}")
        counts[status] += 1
        seen.add(key)
    return dict(approved=counts["approved"], revise=counts["revise"], pending=len(rows)-len(seen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--approved-dir", type=Path, help="Export JSONL only after complete approval")
    parser.add_argument("--output", type=Path, default=Path("data/eval/review.html"))
    args = parser.parse_args()
    if args.approved_dir and not args.check:
        parser.error("--approved-dir requires --check")
    rows = pending()
    if args.check:
        decisions = json.loads(args.check.read_text())
        result = check(rows, decisions)
        print(json.dumps(result))
        if result["approved"] != len(rows):
            raise SystemExit(1)
        if args.approved_dir:
            args.approved_dir.mkdir(exist_ok=True, parents=True)
            reviewers = {d["id"]: d["reviewer"] for d in decisions}
            for split in ("dev", "test"):
                with (args.approved_dir/f"{split}.jsonl").open("x") as f:
                    for row in rows:
                        if row["id"].startswith(split+"-"):
                            item = dict(row, reviewer=reviewers[row["id"]], review_status="approved")
                            print(json.dumps(item, ensure_ascii=False), file=f)
        return
    template = Path(__file__).with_name("evalset").joinpath("review.html").read_text()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(template.replace("__CASES__", json.dumps(rows).replace("<", "\\u003c")))


if __name__ == "__main__":
    main()
