import argparse
import fcntl
import json
import logging
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .arxiv import Client, FetchError, query
from .pipeline import collect, connect, download, permissions, records


def run(args):
    with closing(connect(args.data)) as db:
        if args.command == "export":
            for paper in records(db, args.history):
                print(json.dumps(paper, ensure_ascii=False))
            return 0
        with (args.data / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
            return int(failed or failures > 0)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="python3 -m papermind")
    parser.add_argument("--data", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)
    sync = commands.add_parser("sync")
    sync.add_argument("--topic")
    sync.add_argument("--category")
    sync.add_argument("--initial", type=int, default=100)
    sync.add_argument("--full", action="store_true")
    sync.add_argument("--interval", type=int, default=0, help="Seconds between runs")
    pdf = commands.add_parser("download")
    for command in (sync, pdf):
        command.add_argument("--permissions", type=Path, required=command is pdf)
        command.add_argument("--contact", default=os.environ.get("PAPERMIND_CONTACT"))
    commands.add_parser("export").add_argument("--history", action="store_true")
    args = parser.parse_args()
    if args.command != "export" and not args.contact:
        parser.error("Set PAPERMIND_CONTACT or pass --contact with an operator email")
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
