"""Single-user, read-only FastAPI workspace for a local PaperMind library."""
from collections import OrderedDict
from contextlib import asynccontextmanager, closing, ExitStack
import fcntl
import logging
import os
from pathlib import Path
import re
import sqlite3
from threading import Lock
from time import monotonic
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import hybrid, passages, rag, rerank, rewrite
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
        if not self.path.is_file():
            return
        # Keep the same read-only corpus for the lifetime of this cache.
        lock = stack.enter_context((data / "worker.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with self.db() as db:
            self.papers = [dict(paper_id=pid, title=title, year=year, source_url=url,
                                version=version, passages=n)
                           for pid, title, year, url, version, n in db.execute("""
                SELECT json_extract(payload,'$.paper_id'), json_extract(payload,'$.title'),
                       json_extract(payload,'$.year'), json_extract(payload,'$.source_url'),
                       json_extract(payload,'$.version'), count(*)
                FROM chunks GROUP BY 1,2,3,4,5 ORDER BY 2 COLLATE NOCASE
            """)]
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

    def db(self):
        return closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True))

    def query(self, request):
        if not self.papers:
            raise HTTPException(503, "No index loaded. Build the library and restart PaperMind.")
        question = request.question
        query = rewrite.clean(question) if request.rewrite else question
        filters = dict(paper_id=request.paper_id)
        with self.db() as db:
            if request.method == "keyword":
                hits = list(passages.search(db, query, request.limit, **filters))
            elif not self.index:
                raise HTTPException(503, "Vector index missing. Choose keyword search or run embed and restart.")
            elif request.method == "hybrid":
                hits = hybrid.search(db, self.index, query, limit=request.limit, **filters)
            else:
                hits = rerank.candidates(db, self.index, query, self.scorer, rerank_titles=True, **filters)
        response = dict(question=question, query=query, mode=request.mode, method=request.method)
        if request.mode == "ask":
            result = rag.answer_from_hits(hits, self.llm, question, limit=request.limit, budget=4096,
                                          collection=self.index.name if self.index else None,
                                          encoder=self.scorer if request.method == "reranked" else None)
            lookup = {hit["chunk_id"]: hit for hit in hits}
            hits = [lookup[key] for key in result["context_ids"]]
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
            response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; object-src 'none'"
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

    @app.post("/api/query")
    def query(request: Query):
        start = monotonic()
        try:
            value, cached = app.state.cache.resolve(request, app.state.workspace.query)
        except HTTPException:
            raise
        except Exception as exc:
            logging.exception("PaperMind inference failed")
            raise HTTPException(503, "Inference failed. Check the server log or try keyword search.") from exc
        return dict(value, cached=cached, elapsed_ms=round(1000*(monotonic()-start), 2))

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
