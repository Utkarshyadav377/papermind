"""Import local papers into the same catalog and passage snapshot as CLI papers."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import HTTPException
import pymupdf as pdf

from . import documents, passages, pipeline
from .chunking import Config
from .parsing import parse_pdf, SCHEMA

# PyMuPDF objects must never be used concurrently.
pdf_lock = Lock()
MAX_BYTES = 25 * 1024 * 1024


def catalog(data):
    path = data / "papers.sqlite3"
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return {(p["paper_id"], p["version"]): p for p in pipeline.records(db, history=True)}


def pdf_path(data, record):
    if record.get("pdf_path"):
        path = (data / record["pdf_path"]).resolve()
        if path.is_relative_to(data.resolve()) and path.is_file() and path.suffix.lower() == ".pdf":
            return path


def extract(path, name):
    try:
        with pdf_lock:
            with pdf.open(path) as doc:
                if not doc.is_pdf or doc.needs_pass or not 1 <= len(doc) <= 200:
                    raise ValueError
                meta = doc.metadata
            document = parse_pdf(path, meta.get("title") or None)
    except (RuntimeError, ValueError, pdf.FileDataError) as exc:
        raise HTTPException(422, "Use an unlocked PDF with readable text and 1–200 pages.") from exc
    if document["warnings"]:
        raise HTTPException(422, "Extraction needs review. Check for scanned or unreadable pages.")
    document["title"] = document["title"] or Path(name).stem or "Untitled"
    return document, meta.get("author") or ""


def ingest(workspace, content, name):
    digest = sha256(content).hexdigest()
    pid = "local-" + digest[:24]
    data = workspace.data
    if any(p["paper_id"] == pid for p in workspace.papers):
        raise HTTPException(409, "This PDF is already in the library.")
    relative = f"pdfs/{pid}.pdf"
    parsed = f"documents/{pid}.json"
    if (data / relative).exists() or (data / parsed).exists():
        raise HTTPException(409, "This PDF already exists on disk. Rebuild the passage index.")
    with TemporaryDirectory(dir=data) as tmp:
        path = Path(tmp) / "source.pdf"
        path.write_bytes(content)
        document, author = extract(path, name)
        paper = dict(paper_id=pid, version="local", year=None, source_url=None,
                     title=document["title"], authors=[author] if author else [])
        document["source"] = dict(paper, pdf_path=relative, sha256=digest)
        fingerprint = json.dumps([SCHEMA, digest, paper["title"]])
        new = not workspace.path.exists()
        synced = False
        try:
            with closing(pipeline.connect(data)) as db, db:
                if new:
                    config = Config()
                else:
                    db.execute("ATTACH DATABASE ? AS snapshot", (str(workspace.path),))
                    config = Config(**json.loads(db.execute("SELECT config FROM settings").fetchone()[0]))
                # Build a separate one-paper snapshot for scoped vector synchronization.
                staged = Path(tmp) / "upload.db"
                with closing(sqlite3.connect(staged)) as stage, stage:
                    try:
                        passages.build(stage, [(document, paper)], config)
                    except ValueError as exc:
                        raise HTTPException(422, "No searchable text. Check the PDF and tokenizer.") from exc
                if not new:
                    db.execute("ATTACH DATABASE ? AS incoming", (str(staged),))
                    offset = db.execute("SELECT coalesce(max(rowid),0) FROM snapshot.chunks").fetchone()[0]
                    db.execute("INSERT INTO snapshot.chunks(rowid,id,payload) "
                               "SELECT rowid+?,id,payload FROM incoming.chunks", (offset,))
                    db.execute("INSERT INTO snapshot.lookup(rowid,text,section,title) "
                               "SELECT rowid+?,text,section,title FROM incoming.lookup", (offset,))
                db.execute("INSERT INTO papers(paper_id,revision,metadata,processing_status,pdf_path) "
                           "VALUES(?,1,?,'completed',?)", (pid, json.dumps(paper), relative))
                db.execute("INSERT INTO documents VALUES(?,1,'completed',?,?,NULL)",
                           (pid, fingerprint, parsed))
                (data / "pdfs").mkdir(exist_ok=True)
                path.replace(data / relative)
                documents.write_json(data / parsed, document)
                if workspace.index:
                    synced = True
                    workspace.index.sync(staged, paper_id=pid)
                if new:
                    staged.replace(workspace.path)
        except Exception:
            for target in (data / relative, data / parsed):
                target.unlink(missing_ok=True)
            if new:
                workspace.path.unlink(missing_ok=True)
            if synced:
                workspace.index.delete(pid)
            raise
    workspace.refresh()
    return next(p for p in workspace.papers if p["paper_id"] == pid)


def render(path, number, locations, quote):
    with pdf_lock, pdf.open(path) as doc:
        if not 1 <= number <= len(doc):
            raise HTTPException(404, "No such page.")
        page = doc[number - 1]
        boxes = [pdf.Rect(item["bbox"]) for item in locations if item["page"] == number]
        matches = [r for r in page.search_for(quote) if any(r.intersects(b) for b in boxes)] if quote else []
        for rect in matches or boxes:
            page.draw_rect(rect, color=None, fill=(1, .78, .08), fill_opacity=.35)
        scale = min(2, 2000 / max(page.rect.width, page.rect.height, 1))
        return page.get_pixmap(matrix=pdf.Matrix(scale, scale)).tobytes("png"), len(doc), bool(matches)


def bibtex(paper):
    def escape(value):
        chars = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
        return "".join(chars.get(c, "\\" + c if c in "{}%&#_$" else c)
                       for c in " ".join(str(value).split()))

    key = re.sub(r"[^A-Za-z0-9.-]", "-", paper["paper_id"])
    fields = dict(title=paper["title"], author=" and ".join(paper["authors"]),
                  year=paper["year"], url=paper["source_url"])
    if re.fullmatch(r"v\d+", paper["version"] or "") and "arxiv.org/" in (paper["source_url"] or ""):
        fields.update(eprint=paper["paper_id"] + paper["version"], archivePrefix="arXiv")
    lines = [f"  {k} = {{{escape(v)}}}" for k, v in fields.items() if v]
    return "@misc{" + key + ",\n" + ",\n".join(lines) + "\n}\n"
