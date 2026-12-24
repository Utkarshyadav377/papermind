"""Build an isolated ten-paper QASPER library for the browser demo."""
from pathlib import Path
import sqlite3
import tempfile
from contextlib import closing

from . import qasper
from .eval_data import corpus
from papermind.chunking import Config
from papermind.passages import build


def main():
    qasper.download(qasper.ROOT)
    folder = Path("data/workspace/indexes")
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "section-aware.sqlite3"
    if dest.exists():
        print(f"Keeping existing {dest}")
        return
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "demo.db"
        with closing(sqlite3.connect(path)) as db, db:
            print(build(db, corpus("test"), Config(size=160, overlap=20)))
        dest.hardlink_to(path)


if __name__ == "__main__":
    main()
