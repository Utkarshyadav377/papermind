"""Build an atomic SQLite FTS5 snapshot per strategy, and search it locally."""
import argparse
import fcntl
import json
import re
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from .chunking import Config, STRATEGIES, passages
from .pipeline import records
from . import rewrite


def build(db, sources, config):
    db.executescript("""
        CREATE TABLE settings(config TEXT);
        CREATE TABLE chunks(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE VIRTUAL TABLE lookup USING fts5(text, section, title);
    """)
    db.execute("INSERT INTO settings VALUES(?)", (json.dumps(asdict(config)),))
    counts = dict(documents=0, passages=0, parents=0, tokens=0)
    for document, paper in sources:
        counts["documents"] += 1
        for item in passages(document, paper, config):
            row = db.execute("INSERT INTO chunks VALUES(?,?)",
                             (item["chunk_id"], json.dumps(item, ensure_ascii=False)))
            if item["role"] == "parent":
                counts["parents"] += 1
                continue
            db.execute("INSERT INTO lookup(rowid,text,section,title) VALUES(?,?,?,?)",
                       (row.lastrowid, item["text"], " ".join(item["section_path"]), item["title"]))
            counts["passages"] += 1
            counts["tokens"] += item["token_count"]
    if not counts["passages"]:
        raise ValueError("No indexable content. Parse PDFs first or pass --document.")
    return counts


def search(db, query, limit=5, *, paper_id=None, year=None, version=None, section=None):
    # FTS5 splits underscores. Quote the whole identifier as a phrase so
    # W_O never matches a standalone W or O in an unrelated equation.
    terms = list(dict.fromkeys(re.findall(r"[^\W_]+(?:_+[^\W_]+)*", query.casefold())))
    if not terms or sum(len(re.findall(r"[^\W_]+", term)) for term in terms) > 64 or not 1 <= limit <= 100:
        raise ValueError("Use 1–64 search terms and a limit of 1–100")
    expression = " OR ".join(f'"{word}"' for word in terms)
    rows = db.execute("""
        SELECT chunks.payload, bm25(lookup,1.0,0.6,0.2) AS score
        FROM lookup JOIN chunks ON chunks.rowid=lookup.rowid
        WHERE lookup MATCH :expression
          AND (:pid IS NULL OR json_extract(chunks.payload, '$.paper_id')=:pid)
          AND (:year IS NULL OR json_extract(chunks.payload, '$.year')=:year)
          AND (:version IS NULL OR json_extract(chunks.payload, '$.version')=:version)
          AND (:section IS NULL OR EXISTS (
                SELECT 1 FROM json_each(chunks.payload, '$.section_path') WHERE value=:section))
        ORDER BY score, chunks.rowid LIMIT :count
    """, dict(expression=expression, pid=paper_id, year=year, version=version,
              section=section, count=limit))
    for payload, score in rows:
        result = json.loads(payload)
        result["score"] = -score
        if result["parent_id"]:
            parent = db.execute("SELECT payload FROM chunks WHERE id=?", (result["parent_id"],)).fetchone()
            result["parent"] = json.loads(parent[0])
        yield result


def sources(args):
    if args.document:
        doc = json.loads(args.document.read_text(encoding="utf8"))
        source = doc.get("source", {})
        yield doc, dict(paper_id=args.paper_id or source.get("paper_id") or args.document.stem,
                        version=source.get("version", "local"), year=args.year or source.get("year"),
                        source_url=source.get("source_url"))
        return
    path = (args.data / "papers.sqlite3").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for paper in records(db):
            if paper["parse_status"] != "completed" or paper["processing_status"] != "completed":
                continue
            doc = json.loads((args.data / paper["document_path"]).read_text(encoding="utf8"))
            for key in ("paper_id", "version"):
                if doc["source"][key] != paper[key]:
                    raise ValueError(f"Document metadata mismatch for {paper['paper_id']}")
            yield doc, paper


def index(args, path):
    config = Config(args.strategy, args.size, args.overlap, args.model_limit, args.encoding)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (args.data / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / "passages.sqlite3"
            with closing(sqlite3.connect(tmp)) as db, db:
                counts = build(db, sources(args), config)
            tmp.replace(path)
    return dict(counts, config=asdict(config), index=str(path))


def configure(commands):
    chunk = commands.add_parser("chunk", help="Rebuild a passage search index")
    chunk.add_argument("--size", type=int, default=350)
    chunk.add_argument("--overlap", type=int, default=50)
    chunk.add_argument("--model-limit", type=int, default=8192)
    chunk.add_argument("--encoding", default="cl100k_base")
    chunk.add_argument("--document", type=Path, help="Index only this Phase 2 JSON document")
    chunk.add_argument("--paper-id")
    chunk.add_argument("--year", type=int)
    find = commands.add_parser("search", help="Search a passage index")
    find.add_argument("query")
    rewrite.configure(find)
    find.add_argument("--limit", type=int, default=5)
    export = commands.add_parser("passages", help="Export searchable passages as JSONL")
    export.add_argument("--include-parents", action="store_true")
    for command in (chunk, find, export):
        command.add_argument("--strategy", choices=STRATEGIES, default="section-aware")


def run(args):
    path = args.data / "indexes" / f"{args.strategy}.sqlite3"
    if args.command == "chunk":
        if not args.document and (args.paper_id or args.year):
            raise ValueError("--paper-id and --year require --document")
        try:
            print(json.dumps(index(args, path)))
        except (KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError(f"Invalid Phase 2 document ({exc})") from exc
        return 0
    if not path.is_file():
        raise ValueError(f"Run chunk --strategy {args.strategy} first")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if args.command == "search":
            query, info = rewrite.prepare(args)
            for item in search(db, query, args.limit):
                if info:
                    item["rewrite"] = info
                print(json.dumps(item, ensure_ascii=False))
        else:
            sql = "SELECT payload FROM chunks"
            if not args.include_parents:
                sql += " WHERE rowid IN (SELECT rowid FROM lookup)"
            for row in db.execute(sql + " ORDER BY rowid"):
                print(row[0])
    return 0
