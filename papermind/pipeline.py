import json
import logging
import sqlite3
from datetime import datetime, timedelta

from .arxiv import FetchError, VERSION


def connect(directory):
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "papers.sqlite3")
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS papers (
            paper_id TEXT NOT NULL, revision INTEGER NOT NULL, metadata TEXT NOT NULL,
            processing_status TEXT NOT NULL DEFAULT 'metadata_only',
            pdf_path TEXT, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT,
            PRIMARY KEY(paper_id, revision)
        );
        CREATE TABLE IF NOT EXISTS documents (
            paper_id TEXT NOT NULL, revision INTEGER NOT NULL, status TEXT NOT NULL,
            fingerprint TEXT, document_path TEXT, last_error TEXT,
            PRIMARY KEY(paper_id, revision)
        );
        CREATE TABLE IF NOT EXISTS checkpoints (search TEXT PRIMARY KEY, newest TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS throttle (singleton INTEGER PRIMARY KEY, next_request REAL);
        INSERT OR IGNORE INTO throttle VALUES (1, 0);
    """)
    return db


def collect(db, client, search, initial, full=False):
    row = db.execute("SELECT newest FROM checkpoints WHERE search=?", (search,)).fetchone()
    cutoff = None
    if row and not full:
        cutoff = (datetime.fromisoformat(row[0]) - timedelta(days=1)).isoformat()
    limit = 30000 if cutoff or full else initial
    start = 0
    newest = None
    previous = None
    while start < limit:
        size = min(100, limit - start)
        total, page = client.page(search, start, size)
        if not page and start < total:
            raise FetchError(f"Unexpected empty page at {start}")
        if len(page) > size or start + len(page) > total:
            raise FetchError("Inconsistent page count")
        reached = False
        with db:
            for paper in page:
                updated = paper["updated"]
                if previous and updated > previous:
                    raise FetchError("Results out of order, retry scan")
                previous = updated
                newest = newest or updated
                if cutoff and updated < cutoff:
                    reached = True
                    break
                db.execute("""INSERT INTO papers(paper_id,revision,metadata) VALUES(?,?,?)
                              ON CONFLICT(paper_id,revision) DO UPDATE SET metadata=excluded.metadata""",
                           (paper["paper_id"], int(paper["version"][1:]), json.dumps(paper)))
        start += len(page)
        if reached or start >= total:
            break
    else:
        if cutoff or full:
            raise FetchError("Scan reached 30,000 results. Narrow the search.")
    if newest:
        with db:
            db.execute("""INSERT INTO checkpoints VALUES(?,?) ON CONFLICT(search)
                          DO UPDATE SET newest=max(newest,excluded.newest)""", (search, newest))
    logging.info("Fetched %d search results for %s", start, search)


def permissions(path):
    allowed = set()
    if path:
        for line in path.read_text(encoding="utf8").splitlines():
            key = line.partition("#")[0].strip()
            if key:
                if not VERSION.fullmatch(key):
                    raise ValueError(f"Expected a versioned arXiv ID: {key}")
                allowed.add(key)
    return allowed


def download(db, client, directory, allowed):
    failed = 0
    (directory / "pdfs").mkdir(exist_ok=True)
    for key in sorted(allowed):
        pid, version = VERSION.fullmatch(key).groups()
        params = (pid, int(version))
        row = db.execute("SELECT * FROM papers WHERE paper_id=? AND revision=?", params).fetchone()
        if not row:
            continue
        relative = "pdfs/" + key.replace("/", "_") + ".pdf"
        path = directory / relative
        if row["processing_status"] == "completed" and path.is_file():
            continue
        with db:
            db.execute("DELETE FROM documents WHERE paper_id=? AND revision=?", params)
            db.execute("""UPDATE papers SET processing_status='downloading', attempts=attempts+1,
                          last_error=NULL, pdf_path=NULL WHERE paper_id=? AND revision=?""", params)
        try:
            client.download(key, path)
        except (FetchError, OSError) as exc:
            logging.error("Download failed for %s: %s", key, exc)
            failed += 1
            status, relative, error = "failed", None, str(exc)
        else:
            status, error = "completed", None
        with db:
            db.execute("""UPDATE papers SET processing_status=?,pdf_path=?,last_error=?
                          WHERE paper_id=? AND revision=?""", (status, relative, error, *params))
    return failed


def records(db, history=False):
    sql = """SELECT p.*, d.status AS parse_status, d.document_path, d.last_error AS parse_error
             FROM papers p LEFT JOIN documents d USING (paper_id,revision)"""
    if not history:
        sql += " WHERE revision=(SELECT max(revision) FROM papers WHERE paper_id=p.paper_id)"
    for row in db.execute(sql + " ORDER BY paper_id,revision"):
        yield {**json.loads(row["metadata"]), **{k: row[k] for k in
               ("processing_status", "pdf_path", "attempts", "last_error",
                "parse_status", "document_path", "parse_error")}}
