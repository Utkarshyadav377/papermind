"""Read-only snapshot of the current collection, without exporting paper content."""
import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path


def rate(success, failure):
    return success / (success + failure) if success + failure else None


def snapshot(db):
    downloads = Counter()
    parses = Counter()
    papers = attempts = 0
    last_id = None
    for pid, state, jobs, parsed in db.execute("""
            SELECT p.paper_id, p.processing_status, p.attempts, d.status
            FROM papers p LEFT JOIN documents d USING (paper_id, revision)
            ORDER BY p.paper_id"""):
        if pid != last_id:
            papers += 1
            last_id = pid
        downloads[state] += 1
        attempts += jobs
        if state == "completed":
            parses[parsed or "pending"] += 1
    return {
        "unique_papers": papers,
        "revisions": downloads.total(),
        "additional_revisions": downloads.total() - papers,
        "download_jobs": attempts,
        "download_status": dict(downloads),
        "download_success_fraction": rate(downloads["completed"], downloads["failed"]),
        "parse_status": dict(parses),
        "clean_parse_fraction": rate(parses["completed"], parses["failed"] + parses["needs_review"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    path = (args.data / "papers.sqlite3").resolve()
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            print(json.dumps(snapshot(db), indent=2))
    except sqlite3.Error as exc:
        parser.error(f"Cannot read {path} ({exc}). Run PaperMind ingestion first.")


if __name__ == "__main__":
    main()
