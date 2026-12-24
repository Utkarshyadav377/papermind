import argparse
import fcntl
import json
import logging
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from . import vector_cli, rewrite
from .arxiv import Client, FetchError, query
from .pipeline import collect, connect, download, permissions, records


def run(args):
    if args.command == "rewrite-query":
        _, info = rewrite.prepare(args)
        print(json.dumps(info, ensure_ascii=False))
        return 0
    if args.command in vector_cli.COMMANDS:
        return vector_cli.run(args)
    if args.command in ("chunk", "search", "passages"):
        from .passages import run as run_passages
        return run_passages(args)
    if args.command == "parse" and args.pdf:
        from .parsing import parse_pdf
        try:
            document = parse_pdf(args.pdf)
        except Exception as exc:
            logging.error("Cannot parse %s: %s", args.pdf, exc)
            return 1
        document["source"] = {"pdf_path": str(args.pdf)}
        print(json.dumps(document, ensure_ascii=False, indent=2))
        return 0
    with closing(connect(args.data)) as db:
        if args.command == "export":
            for paper in records(db, args.history):
                print(json.dumps(paper, ensure_ascii=False))
            return 0
        with (args.data / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "parse" or args.parse:
                from .documents import parse_batch
                if args.command == "parse":
                    return int(bool(parse_batch(db, args.data, args.force)))
            allowed = permissions(args.permissions)
            client = Client(db, args.contact)
            failed = False
            if args.command == "sync":
                try:
                    collect(db, client, query(args.topic, args.category), args.initial, args.full)
                except FetchError:
                    logging.exception("Search failed. Checkpoint retained.")
                    failed = True
            failures = download(db, client, args.data, allowed)
            logging.info("PDF failures: %d", failures)
            if args.parse:
                failures += parse_batch(db, args.data)
            return int(failed or failures > 0)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="python3 -m papermind")
    parser.add_argument("--data", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("rewrite-query", help="Preview a retrieval query without searching")
    preview.add_argument("query")
    preview.add_argument("--device", choices=["cpu", "cuda", "mps"])
    rewrite.configure(preview)
    preview.set_defaults(rewrite_mode="rules")
    sync = commands.add_parser("sync")
    sync.add_argument("--topic")
    sync.add_argument("--category")
    sync.add_argument("--initial", type=int, default=100)
    sync.add_argument("--full", action="store_true")
    sync.add_argument("--interval", type=int, default=0, help="Seconds between runs")
    pdf = commands.add_parser("download")
    for command in (sync, pdf):
        command.add_argument("--parse", action="store_true", help="Parse downloaded revisions")
        command.add_argument("--permissions", type=Path, required=command is pdf)
        command.add_argument("--contact", default=os.environ.get("PAPERMIND_CONTACT"))
    parse = commands.add_parser("parse", help="Parse all downloaded revisions")
    mode = parse.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true", help="Rebuild even unchanged documents")
    mode.add_argument("--pdf", type=Path, help="Parse one local PDF to stdout without database writes")
    commands.add_parser("export").add_argument("--history", action="store_true")
    from .passages import configure
    configure(commands)
    vector_cli.configure(commands)
    args = parser.parse_args()
    if args.command in ("sync", "download") and not args.contact:
        parser.error("Set PAPERMIND_CONTACT or pass --contact with an operator email")
    if args.command == "parse" or getattr(args, "parse", False):
        from importlib.util import find_spec
        if not find_spec("pymupdf"):
            parser.error("Install the PDF dependency with python -m pip install -r requirements.txt")
    interval = getattr(args, "interval", 0)
    if args.command == "sync":
        if not 1 <= args.initial <= 30000 or interval < 0:
            parser.error("Use --initial 1..30000 and a nonnegative --interval")
        try:
            query(args.topic, args.category)
        except ValueError as exc:
            parser.error(str(exc))
    while True:
        try:
            code = run(args)
        except (ValueError, OSError, sqlite3.Error) as exc:
            logging.error("%s", exc)
            code = 1
        if not interval:
            return code
        time.sleep(interval)


if __name__ == "__main__":
    raise SystemExit(main())
