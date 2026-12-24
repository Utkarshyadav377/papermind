"""Measure synthetic Atom ingestion and PDF refresh under a controlled workload."""
import argparse
import hashlib
import json
import platform
import statistics
import tempfile
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

from papermind.documents import parse_batch
from papermind.metrics import snapshot
from papermind.pipeline import collect, connect
from .workloads import Replay, generate, headings


def elapsed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    duration = time.perf_counter() - start
    if result:
        raise RuntimeError(f"Batch reported {result} failures")
    return duration


def output_hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (root / "documents").glob("*.json")}


def evaluate(root, count):
    matched = predicted = expected = pages = warnings = 0
    for i in range(count):
        doc = json.loads((root / "documents" / f"{i}.json").read_text())
        labels = set(enumerate(headings(i), 1))
        actual = [(s["page"], s["heading"]) for s in doc["sections"]]
        matched += len(labels.intersection(actual))
        predicted += len(actual)
        expected += len(labels)
        pages += len(doc["pages"])
        warnings += bool(doc["warnings"])
    return dict(pages=pages, documents_with_warnings=warnings,
                matched_headings=matched, predicted_headings=predicted, expected_headings=expected,
                precision=matched / predicted if predicted else None, recall=matched / expected)


def benchmark(records, documents, repeats):
    feed = Replay(records)
    trials = []
    changed = max(1, documents // 10)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for trial in range(repeats):
            with closing(connect(root / str(trial))) as db:
                ingest = elapsed(collect, db, feed, "cat:cs.IR", records)
                first = snapshot(db)
                replay = elapsed(collect, db, feed, "cat:cs.IR", records)
                if first["unique_papers"] != records or first["revisions"] != records or snapshot(db) != first:
                    raise RuntimeError("Unexpected cardinality after ingestion or duplicate replay")
            trials.append(dict(ingest_s=ingest, replay_s=replay))

        with closing(connect(root)) as db:
            collect(db, Replay(documents), "cat:cs.IR", documents)
            for i in range(documents):
                generate(root / f"{i}.pdf", i, 0)
                db.execute("""UPDATE papers SET pdf_path=?, processing_status='completed'
                              WHERE paper_id=?""", (f"{i}.pdf", f"2401.{i:05}"))
            db.commit()
            elapsed(parse_batch, db, root)  # Warm up the PDF engine and prime the cache.
            for iteration, trial in enumerate(trials, 1):
                before = output_hashes(root)
                for i in range(changed):
                    generate(root / f"{i}.pdf", i, iteration)
                trial["incremental_s"] = elapsed(parse_batch, db, root)
                incremental = output_hashes(root)
                differences = {k for k in incremental if before.get(k) != incremental[k]}
                if differences != {f"{i}.json" for i in range(changed)}:
                    raise RuntimeError("Incremental output did not match changed inputs")
                trial["full_s"] = elapsed(parse_batch, db, root, True)
                if incremental != output_hashes(root):
                    raise RuntimeError("Full and incremental JSON outputs differ")
            quality = evaluate(root, documents)
    medians = {key: statistics.median(t[key] for t in trials) for key in trials[0]}
    return {
        "workload": "synthetic-v1", "utc": datetime.now(timezone.utc).isoformat(),
        "environment": dict(os=platform.system(), arch=platform.machine(),
                            python=platform.python_version(), pymupdf=pymupdf.__version__),
        "records_per_pass": records, "stored_revisions_after_replay": first["revisions"],
        "documents": documents, "changed_per_trial": changed, "quality": quality,
        "trials": trials, "medians": medians,
        "records_per_second": records / medians["ingest_s"],
        "full_pages_per_second": quality["pages"] / medians["full_s"],
        "refresh_time_reduction_pct": 100 * (1 - medians["incremental_s"] / medians["full_s"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=10000)
    parser.add_argument("--documents", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.records <= 30000 or not 1 <= args.documents <= 30000 or args.repeats < 1:
        parser.error("Use 1–30000 records and documents, and at least one repeat")
    print(json.dumps(benchmark(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
