"""CLI for vector ingestion, filtered retrieval and document lifecycle."""
import fcntl
import json
import os
from contextlib import closing

from .chunking import STRATEGIES
from .embeddings import Encoder, MODELS

COMMANDS = ("embed", "semantic-search", "vector-delete")


def configure(commands):
    embed = commands.add_parser("embed", help="Synchronize passages with Qdrant")
    embed.add_argument("--batch-size", type=int, default=16)
    embed.add_argument("--force", action="store_true", help="Re-encode unchanged passages")
    search = commands.add_parser("semantic-search", help="Search Qdrant by cosine similarity")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=5)
    search.add_argument("--year", type=int)
    search.add_argument("--section")
    search.add_argument("--version")
    delete = commands.add_parser("vector-delete", help="Remove a paper from one vector collection")
    for command in (embed, search, delete):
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
            if args.command == "embed":
                path = args.data / "indexes" / f"{args.strategy}.sqlite3"
                if not path.is_file():
                    raise ValueError(f"Run chunk --strategy {args.strategy} first")
                print(json.dumps(index.sync(path, args.batch_size, args.paper_id, args.force)))
            elif args.command == "vector-delete":
                print(json.dumps(dict(collection=index.name, removed=index.delete(args.paper_id))))
            else:
                for hit in index.search(args.query, args.limit, paper_id=args.paper_id, year=args.year,
                                        section=args.section, version=args.version):
                    print(json.dumps(hit, ensure_ascii=False))
    return 0
