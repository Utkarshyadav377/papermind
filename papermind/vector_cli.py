"""CLI for vector ingestion, filtered retrieval and document lifecycle."""
import fcntl
import json
import os
import sqlite3
from contextlib import closing

from .hybrid import CANDIDATES, LIMIT, RRF_K
from .chunking import STRATEGIES
from .embeddings import Encoder, MODELS
from .rag import LocalGenerator, MIN_SCORE, ask

COMMANDS = ("embed", "semantic-search", "hybrid-search", "vector-delete", "ask")


def configure(commands):
    embed = commands.add_parser("embed", help="Synchronize passages with Qdrant")
    embed.add_argument("--batch-size", type=int, default=16)
    embed.add_argument("--force", action="store_true", help="Re-encode unchanged passages")
    search = commands.add_parser("semantic-search", help="Search Qdrant by cosine similarity")
    hybrid = commands.add_parser("hybrid-search", help="Fuse BM25 and Qdrant rankings")
    hybrid.add_argument("--candidates", type=int, default=CANDIDATES, help="Results per retriever (default 30)")
    hybrid.add_argument("--rrf-k", type=int, default=RRF_K, help="Fusion constant (default 60)")
    qa = commands.add_parser("ask", help="Answer a question from cited Qdrant passages")
    qa.add_argument("--min-score", type=float, default=MIN_SCORE)
    qa.add_argument("--context-tokens", type=int, default=4096)
    for command in (search, hybrid, qa):
        command.add_argument("query")
        command.add_argument("--limit", type=int, default=LIMIT if command is hybrid else 5,
                             help="Maximum results (default %(default)s)")
        command.add_argument("--year", type=int)
        command.add_argument("--section")
        command.add_argument("--version")
    delete = commands.add_parser("vector-delete", help="Remove a paper from one vector collection")
    for command in (embed, search, hybrid, delete, qa):
        command.add_argument("--paper-id", required=command is delete)
        command.add_argument("--strategy", choices=STRATEGIES, default="section-aware")
        command.add_argument("--model", choices=MODELS, default="bge-small")
        command.add_argument("--namespace", default=os.getenv("PAPERMIND_NAMESPACE"))
        command.add_argument("--device", choices=["cpu", "cuda", "mps"])


def run(args):
    try:
        from qdrant_client import QdrantClient
        from .vectors import VectorIndex
    except ImportError as exc:
        raise ValueError("Install vector dependencies from requirements-vectors.txt") from exc
    url = os.getenv("PAPERMIND_QDRANT_URL")
    if url and not args.namespace:
        raise ValueError("Set PAPERMIND_NAMESPACE to identify the remote collection owner and corpus")
    args.data.mkdir(parents=True, exist_ok=True)
    with (args.data / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        options = (dict(url=url, api_key=os.getenv("PAPERMIND_QDRANT_API_KEY"), timeout=60)
                   if url else dict(path=str(args.data / "qdrant")))
        with closing(QdrantClient(**options)) as client:
            index = VectorIndex(client, Encoder(args.model, args.device),
                                args.strategy, args.namespace or "papermind", server=bool(url))
            if args.command in ("embed", "hybrid-search"):
                path = args.data / "indexes" / f"{args.strategy}.sqlite3"
                if not path.is_file():
                    raise ValueError(f"Run chunk --strategy {args.strategy} first")
            if args.command == "embed":
                print(json.dumps(index.sync(path, args.batch_size, args.paper_id, args.force)))
            elif args.command == "vector-delete":
                print(json.dumps(dict(collection=index.name, removed=index.delete(args.paper_id))))
            else:
                filters = dict(paper_id=args.paper_id, year=args.year, section=args.section, version=args.version)
                if args.command == "ask":
                    result = ask(index, LocalGenerator(args.device), args.query, limit=args.limit,
                                 min_score=args.min_score, budget=args.context_tokens, **filters)
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                    return 0
                if args.command == "hybrid-search":
                    from .hybrid import search
                    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                        hits = search(db, index, args.query, args.limit, args.candidates, args.rrf_k, **filters)
                else:
                    hits = index.search(args.query, args.limit, **filters)
                for hit in hits:
                    print(json.dumps(hit, ensure_ascii=False))
    return 0
