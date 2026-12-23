"""Persist independent parsing state per ingested revision."""
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .parsing import SCHEMA, parse_pdf


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(document, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def parse_batch(db, directory, force=False):
    failures = 0
    rows = db.execute("""
        SELECT p.*, d.status, d.fingerprint, d.document_path
        FROM papers p LEFT JOIN documents d USING (paper_id, revision)
        WHERE processing_status='completed' AND pdf_path IS NOT NULL
    """).fetchall()
    for row in rows:
        key = row["paper_id"], row["revision"]
        source = directory / row["pdf_path"]
        relative = Path("documents") / (source.stem + ".json")
        fingerprint = None
        try:
            metadata = json.loads(row["metadata"])
            with source.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            fingerprint = json.dumps([SCHEMA, digest, metadata["title"]])
            if (not force and row["status"] in ("completed", "needs_review")
                    and fingerprint == row["fingerprint"] and (directory / relative).is_file()):
                continue
            document = parse_pdf(source, metadata["title"])
            document["source"] = {k: metadata[k] for k in ("paper_id", "version", "source_url")}
            document["source"].update(pdf_path=row["pdf_path"], sha256=digest)
            write_json(directory / relative, document)
            error = None
            status = "needs_review" if document["warnings"] else "completed"
            if document["warnings"]:
                logging.warning("%s: %s", source, document["warnings"])
        except Exception as exc:
            logging.exception("Failed to parse %s", source)
            status, error, relative = "failed", str(exc), None
            failures += 1
        with db:
            db.execute("""INSERT OR REPLACE INTO documents
                       (paper_id,revision,status,fingerprint,document_path,last_error)
                       VALUES(?,?,?,?,?,?)""",
                       (*key, status, fingerprint, str(relative) if relative else None, error))
    logging.info("Parsing failures: %d", failures)
    return failures
