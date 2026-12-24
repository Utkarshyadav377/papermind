"""CLI for vector ingestion, filtered retrieval and document lifecycle."""
import fcntl
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .hybrid import CANDIDATES, LIMIT, RRF_K
from .chunking import STRATEGIES
from .embeddings import Encoder, MODELS
from .rag import LocalGenerator, MIN_SCORE, ask, ask_reranked
from . import rerank, rewrite

COMMANDS = ("embed", "semantic-search", "hybrid-search", "rerank-search", "vector-delete", "ask")


def configure(commands):
    embed = commands.add_parser("embed", help="Synchronize passages with Qdrant")
    embed.add_argument("--batch-size", type=int, default=16)
    embed.add_argument("--force", action="store_true", help="Re-encode unchanged passages")
    search = commands.add_parser("semantic-search", help="Search Qdrant by cosine similarity")
    hybrid = commands.add_parser("hybrid-search", help="Fuse BM25 and Qdrant rankings")
    hybrid.add_argument("--candidates", type=int, default=CANDIDATES, help="Results per retriever (default 30)")
    hybrid.add_argument("--rrf-k", type=int, default=RRF_K, help="Fusion constant (default 60)")
    qa = commands.add_parser("ask", help="Answer a question from cited Qdrant passages")
    ranked = commands.add_parser("rerank-search", help="Rescore the top 20 hybrid passages")
    for command in (ranked, qa):
        command.add_argument("--reranker", choices=rerank.MODELS,
                             default="minilm" if command is ranked else None)
        command.add_argument("--per-paper", type=int, default=2, help="Soft limit before backfilling")
        command.add_argument("--expand-parents", action="store_true")
        command.add_argument("--rerank-titles", action="store_true", help="Include paper titles during scoring")
        cutoff = command.add_mutually_exclusive_group()
        cutoff.add_argument("--min-logit", type=float, help="Minimum cross-encoder score")
        cutoff.add_argument("--calibration", type=Path, help="Read the model cutoff from a reranking report")
    qa.add_argument("--min-score", type=float, help="Cosine cutoff for dense QA only")
    qa.add_argument("--context-tokens", type=int, default=4096)
    for command in (search, hybrid, ranked, qa):
        command.add_argument("query")
        rewrite.configure(command)
        command.add_argument("--limit", type=int, default=LIMIT if command is hybrid else 5,
                             help="Maximum results (default %(default)s)")
        command.add_argument("--year", type=int)
        command.add_argument("--section")
        command.add_argument("--version")
    delete = commands.add_parser("vector-delete", help="Remove a paper from one vector collection")
    for command in (embed, search, hybrid, ranked, delete, qa):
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
    model = getattr(args, "reranker", None)
    if getattr(args, "calibration", None):
        if args.rerank_titles:
            raise ValueError("Passage-only calibration does not apply to title-aware scoring")
        if not model:
            raise ValueError("Specify --reranker for --calibration")
        args.min_logit = rerank.calibrated_threshold(args.calibration, model)
    if args.command == "ask":
        if model and args.min_score is not None:
            raise ValueError("Use --min-logit instead of --min-score with a reranker")
        if not model and (args.min_logit is not None or args.expand_parents or args.rerank_titles or args.per_paper != 2):
            raise ValueError("Specify --reranker for reranking options")
    generator = LocalGenerator(args.device) if args.command == "ask" else None
    if hasattr(args, "query"):
        query, info = rewrite.prepare(args, generator)
    args.data.mkdir(parents=True, exist_ok=True)
    with (args.data / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        options = (dict(url=url, api_key=os.getenv("PAPERMIND_QDRANT_API_KEY"), timeout=60)
                   if url else dict(path=str(args.data / "qdrant")))
        with closing(QdrantClient(**options)) as client:
            index = VectorIndex(client, Encoder(args.model, args.device),
                                args.strategy, args.namespace or "papermind", server=bool(url))
            if model or args.command in ("embed", "hybrid-search"):
                path = args.data / "indexes" / f"{args.strategy}.sqlite3"
                if not path.is_file():
                    raise ValueError(f"Run chunk --strategy {args.strategy} first")
            if args.command == "embed":
                print(json.dumps(index.sync(path, args.batch_size, args.paper_id, args.force)))
            elif args.command == "vector-delete":
                print(json.dumps(dict(collection=index.name, removed=index.delete(args.paper_id))))
            else:
                filters = dict(paper_id=args.paper_id, year=args.year, section=args.section, version=args.version)
                if model:
                    encoder = rerank.CrossEncoder(model, args.device)
                    if args.rerank_titles:
                        filters["rerank_titles"] = True
                    options = dict(limit=args.limit, threshold=args.min_logit,
                                   per_paper=args.per_paper, expand=args.expand_parents)
                    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                        if args.command == "ask":
                            result = ask_reranked(db, index, generator, args.query, encoder,
                                                  retrieval_query=query, budget=args.context_tokens, **options, **filters)
                            if info:
                                result["rewrite"] = info
                            print(json.dumps(result, ensure_ascii=False, indent=2))
                            return 0
                        hits = rerank.select(rerank.candidates(db, index, query, encoder, **filters),
                                             **options)
                elif args.command == "ask":
                    result = ask(index, generator, args.query, limit=args.limit, retrieval_query=query,
                                 min_score=MIN_SCORE if args.min_score is None else args.min_score,
                                 budget=args.context_tokens, **filters)
                    if info:
                        result["rewrite"] = info
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                    return 0
                elif args.command == "hybrid-search":
                    from .hybrid import search
                    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                        hits = search(db, index, query, args.limit, args.candidates, args.rrf_k, **filters)
                else:
                    hits = index.search(query, args.limit, **filters)
                for hit in hits:
                    if info:
                        hit["rewrite"] = info
                    print(json.dumps(hit, ensure_ascii=False))
    return 0
