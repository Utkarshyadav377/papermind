"""Single-user, FastAPI workspace for a local PaperMind library."""
from collections import OrderedDict
from contextlib import asynccontextmanager, closing, ExitStack
import asyncio
import json
import fcntl
import logging
import os
from pathlib import Path
import re
import sqlite3
from threading import Lock
from time import monotonic
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response, Query as Param
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import explain, hybrid, library, overview, passages, rag, reading, rerank, rewrite
from .embeddings import Encoder

STATIC = Path(__file__).parent / "static"


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)
    question: str = Field(min_length=1, max_length=600)
    mode: Literal["ask", "search"] = "ask"
    method: Literal["keyword", "hybrid", "reranked"] = "reranked"
    paper_id: str | None = Field(None, min_length=1, max_length=160)
    limit: int = Field(5, ge=1, le=10)
    rewrite: bool = False

    @field_validator("question")
    @classmethod
    def check_terms(cls, value):
        if not 1 <= len(re.findall(r"[^\W_]+", value)) <= 64:
            raise ValueError("Enter a question with 1–64 search terms.")
        return value


class ResponseCache:
    """Serialize local inference and reuse completed responses, including abstentions."""
    def __init__(self, size=128, ttl=600, clock=monotonic):
        self.size, self.ttl, self.clock = size, ttl, clock
        self.entries = OrderedDict()
        self.hits = self.misses = 0
        self.lock = Lock()

    def resolve(self, key, compute):
        if not self.lock.acquire(timeout=30):
            raise HTTPException(503, "The inference worker is busy. Please retry.")
        try:
            entry = self.entries.pop(key, None)
            if entry and entry[0] > self.clock():
                self.entries[key] = entry
                self.hits += 1
                return entry[1], True
            self.misses += 1
            value = compute(key)
            if self.size and self.ttl:
                self.entries[key] = (self.clock() + self.ttl, value)
                if len(self.entries) > self.size:
                    self.entries.popitem(last=False)
            return value, False
        finally:
            self.lock.release()


class Workspace:
    def __init__(self, data, stack):
        self.path = data / "indexes" / "section-aware.sqlite3"
        self.papers = []
        self.index = None
        self.data = data
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = stack.enter_context((data / "worker.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        self.refresh()
        device = os.getenv("PAPERMIND_DEVICE") or None
        self.llm = rag.LocalGenerator(device)
        self.scorer = rerank.CrossEncoder("minilm", device)
        if (data / "qdrant").is_dir():
            from qdrant_client import QdrantClient
            from .vectors import VectorIndex
            client = stack.enter_context(closing(QdrantClient(path=str(data / "qdrant"))))
            index = VectorIndex(client, Encoder("bge-small", device), "section-aware",
                                os.getenv("PAPERMIND_NAMESPACE") or "papermind")
            if client.collection_exists(index.name):
                self.index = index

    def refresh(self):
        if not self.path.is_file():
            self.files = {}
            return
        metadata = library.catalog(self.data)
        with self.db() as db:
            papers = [dict(paper_id=pid, title=title, year=year, source_url=url,
                                version=version, passages=n)
                           for pid, title, year, url, version, n in db.execute("""
                SELECT json_extract(payload,'$.paper_id'), json_extract(payload,'$.title'),
                       json_extract(payload,'$.year'), json_extract(payload,'$.source_url'),
                       json_extract(payload,'$.version'), count(*)
                FROM chunks GROUP BY 1,2,3,4,5 ORDER BY 2 COLLATE NOCASE
            """)]
        files = {}
        for paper in papers:
            pid = paper["paper_id"]
            record = metadata.get((pid, paper["version"]), {})
            path = library.pdf_path(self.data, record)
            if path:
                files[pid] = path
            paper.update(pdf=bool(path), authors=record.get("authors", []))

        self.files, self.papers = files, papers

    def paper(self, pid):
        for paper in self.papers:
            if paper["paper_id"] == pid:
                return paper
        raise HTTPException(404, "Paper unavailable.")

    def db(self):
        return closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True))

    def query(self, request, emit=None):
        if not self.papers:
            raise HTTPException(503, "Upload a PDF in Library to get started.")
        question = request.question
        query = rewrite.clean(question) if request.rewrite else question
        filters = dict(paper_id=request.paper_id)
        summary = None
        with self.db() as db:
            if request.mode == "ask" and overview.requested(query):
                pid = request.paper_id or (self.papers[0]["paper_id"] if len(self.papers) == 1 else None)
                if not pid:
                    return dict(abstained=True, reason="select_paper", citations=[], question=question, query=query,
                                answer="Select a paper in the paper menu to see its main idea.",
                                mode=request.mode, method="overview", passages=[])
                summary = overview.extract(db, pid)
            if summary:
                hits = [summary[0]]
            elif request.method == "keyword":
                hits = list(passages.search(db, query, request.limit, **filters))
            elif not self.index:
                raise HTTPException(503, "Vector index missing. Choose keyword search or run embed and restart.")
            elif request.method == "hybrid":
                hits = hybrid.search(db, self.index, query, limit=request.limit, **filters)
            elif request.mode == "ask":
                hits = reading.candidates(db, self.index, query, self.scorer, request.paper_id)
            else:
                hits = rerank.candidates(db, self.index, query, self.scorer, rerank_titles=True, **filters)
        response = dict(question=question, query=query, mode=request.mode, method=request.method)
        if request.mode == "ask":
            if summary:
                response["method"] = "overview"
                result = summary[1]
            else:
                result = rag.answer_from_hits(
                    hits, self.llm, question, limit=request.limit, budget=4096, emit=emit, interactive=True,
                    collection=self.index.name if self.index else None,
                    encoder=self.scorer if request.method == "reranked" else None)
            result = explain.synthesize(result, question, self.llm)
            lookup = {hit["chunk_id"]: hit for hit in hits}
            hits = [lookup[key] for key in result["context_ids"]]
            for citation in result["citations"]:
                hit = lookup[citation["chunk_id"]]
                # Section-aware chunks join the recorded block slices with two newlines.
                offset = 0
                for loc in hit["locations"]:
                    end = offset + loc["end"] - loc["start"]
                    if citation["quote"] in rag.normalize(hit["text"][offset:end]):
                        citation["quote_page"] = loc["page"]
                        break
                    offset = end + 2
                sentences = [rag.normalize(t) for t in rag.sentences(hit["text"])]
                if citation["quote"] in sentences:
                    citation["sentence"] = sentences.index(citation["quote"])
            response.update(result)
        elif request.method == "reranked":
            hits = rerank.select(hits, request.limit)
        response["passages"] = hits
        return response


def create_app(data=None):
    @asynccontextmanager
    async def lifespan(app):
        with ExitStack() as stack:
            app.state.workspace = Workspace(Path(data or os.getenv("PAPERMIND_DATA", "data")), stack)
            app.state.cache = ResponseCache()
            yield

    app = FastAPI(title="PaperMind", lifespan=lifespan)

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; object-src 'none'"
        return response

    @app.get("/api/status")
    def status():
        workspace, cache = app.state.workspace, app.state.cache
        return dict(ready=bool(workspace.papers), vectors=bool(workspace.index),
                    papers=len(workspace.papers), passages=sum(p["passages"] for p in workspace.papers),
                    cache=dict(hits=cache.hits, misses=cache.misses, capacity=cache.size, ttl=cache.ttl))

    @app.get("/api/papers")
    def papers():
        return app.state.workspace.papers

    @app.post("/api/upload", status_code=201)
    async def upload(request: Request, name: str = Param("paper.pdf", max_length=255)):
        if request.headers.get("content-type") != "application/pdf":
            raise HTTPException(415, "Send a PDF as application/pdf.")
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > library.MAX_BYTES:
                raise HTTPException(413, "Maximum PDF size is 25 MiB.")
            body.extend(chunk)
        if not body.startswith(b"%PDF-"):
            raise HTTPException(422, "Invalid PDF file.")

        def add():
            cache = app.state.cache
            if not cache.lock.acquire(timeout=30):
                raise HTTPException(503, "Worker busy. Retry later.")
            try:
                result = library.ingest(app.state.workspace, body, name)
                cache.entries.clear()
                return result
            except HTTPException:
                raise
            except Exception as exc:
                logging.exception("PDF upload failed")
                raise HTTPException(503, "Indexing failed. Check the server log.") from exc
            finally:
                cache.lock.release()

        return await run_in_threadpool(add)

    @app.get("/api/page")
    def page(paper_id: str, number: int = Param(1, ge=1), chunk_id: str = "",
             sentence: int | None = Param(None, ge=0)):
        workspace = app.state.workspace
        path = workspace.files.get(paper_id)
        if not path or not path.is_file():
            raise HTTPException(404, "PDF unavailable.")
        locations, quote = [], ""
        if chunk_id:
            with workspace.db() as db:
                row = db.execute("SELECT payload FROM chunks WHERE id=?", (chunk_id,)).fetchone()
            hit = json.loads(row[0]) if row else None
            if not hit or hit["paper_id"] != paper_id:
                raise HTTPException(404, "Passage unavailable.")
            locations = hit["locations"]
            if sentence is not None:
                sentences = rag.sentences(hit["text"])
                if sentence >= len(sentences):
                    raise HTTPException(422, "Sentence outside passage.")
                quote = rag.normalize(sentences[sentence])
        image, total, exact = library.render(path, number, locations, quote)
        return Response(image, media_type="image/png",
                        headers={"X-Pages": str(total), "X-Quote-Match": str(int(exact))})

    @app.get("/api/bibtex")
    def export(paper_id: str):
        paper = app.state.workspace.paper(paper_id)
        return Response(library.bibtex(paper), media_type="application/x-bibtex",
                        headers={"Content-Disposition": 'attachment; filename="papermind.bib"'})

    def resolve(request, emit=None):
        start = monotonic()
        try:
            value, cached = app.state.cache.resolve(
                request, lambda key: app.state.workspace.query(key, emit))
        except HTTPException:
            raise
        except Exception as exc:
            logging.exception("PaperMind inference failed")
            raise HTTPException(503, "Inference failed. Check the server log or try keyword search.") from exc
        return dict(value, cached=cached, elapsed_ms=round(1000*(monotonic()-start), 2))

    @app.post("/api/query")
    def query(request: Query):
        return resolve(request)

    @app.post("/api/stream")
    async def stream(request: Query):
        loop = asyncio.get_running_loop()
        events = asyncio.Queue()

        def produce():
            def emit(text):
                loop.call_soon_threadsafe(events.put_nowait, {"draft": text})
            try:
                event = {"result": resolve(request, emit)}
            except HTTPException as exc:
                event = {"error": exc.detail}
            loop.call_soon_threadsafe(events.put_nowait, event)

        async def lines():
            worker = asyncio.create_task(run_in_threadpool(produce))
            try:
                while True:
                    event = await events.get()
                    yield json.dumps(event) + "\n"
                    if "draft" not in event:
                        break
            finally:
                await worker

        return StreamingResponse(lines(), media_type="application/x-ndjson",
                                 headers={"X-Accel-Buffering": "no"})

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
