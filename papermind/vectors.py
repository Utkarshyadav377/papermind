"""Synchronize a Phase 3 snapshot with one Qdrant cosine collection."""
import json
import re
import sqlite3
import uuid
from contextlib import closing
from itertools import chain

from qdrant_client import models as qm


def filters(paper_id=None, year=None, section=None, version=None):
    fields = {"paper_id": paper_id, "year": year, "section_path": section, "version": version}
    clauses = [qm.FieldCondition(key=k, match=qm.MatchValue(value=v))
               for k, v in fields.items() if v is not None]
    return qm.Filter(must=clauses) if clauses else None


class VectorIndex:
    def __init__(self, client, encoder, strategy, namespace="papermind", *, server=False):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", namespace):
            raise ValueError("Use 1–48 letters, digits, underscores or hyphens in the namespace")
        self.client = client
        self.server = server
        self.encoder = encoder
        self.strategy = strategy
        self.name = f"{namespace}__{strategy}__{encoder.name}__{encoder.spec.revision}__v1"

    def ensure(self, create=False):
        if not self.client.collection_exists(self.name):
            if not create:
                raise ValueError("Collection missing. Run embed for this model and strategy first.")
            self.client.create_collection(
                self.name, vectors_config=qm.VectorParams(
                    size=self.encoder.spec.dimension, distance=qm.Distance.COSINE))
        collection = self.client.get_collection(self.name)
        params = collection.config.params.vectors
        if params.size != self.encoder.spec.dimension or params.distance != qm.Distance.COSINE:
            raise ValueError("Unexpected vector collection configuration")
        if create and self.server:
            for key in ("paper_id", "year", "section_path", "version"):
                if key not in collection.payload_schema:
                    schema = qm.PayloadSchemaType.INTEGER if key == "year" else qm.PayloadSchemaType.KEYWORD
                    self.client.create_payload_index(self.name, field_name=key, field_schema=schema, wait=True)

    def delete(self, paper_id):
        if not paper_id or not paper_id.strip():
            raise ValueError("Deletion requires an exact paper ID")
        self.ensure()
        selector = filters(paper_id=paper_id)
        count = self.client.count(self.name, count_filter=selector, exact=True).count
        if count:
            self.client.delete(self.name, points_selector=qm.FilterSelector(filter=selector), wait=True)
        return count

    def search(self, query, limit=5, **metadata):
        if not query.strip() or not 1 <= limit <= 100:
            raise ValueError("Supply a query and a limit of 1–100")
        self.ensure()
        vector = self.encoder.encode([query], query=True)[0]
        hits = self.client.query_points(self.name, query=vector, query_filter=filters(**metadata),
                                        limit=limit, with_payload=True, with_vectors=False).points
        return [dict(hit.payload, score=hit.score) for hit in hits]

    def _existing(self, db, paper_id):
        # Keep ID reconciliation on disk instead of holding all payloads in memory.
        db.execute("DROP TABLE IF EXISTS temp.remaining")
        db.execute("CREATE TEMP TABLE remaining(id TEXT PRIMARY KEY)")
        offset = None
        while True:
            points, offset = self.client.scroll(self.name, offset=offset, limit=256,
                                                scroll_filter=filters(paper_id=paper_id),
                                                with_payload=False, with_vectors=False)
            db.executemany("INSERT INTO remaining VALUES(?)", ((str(p.id),) for p in points))
            if offset is None:
                break

    def _upload(self, batch):
        vectors = self.encoder.encode([payload["text"] for _, payload in batch])
        points = [qm.PointStruct(id=key, vector=vector, payload=payload)
                  for (key, payload), vector in zip(batch, vectors, strict=True)]
        self.client.upsert(self.name, points=points, wait=True)

    def sync(self, path, batch_size=16, paper_id=None, force=False):
        if not 1 <= batch_size <= 512:
            raise ValueError("Use a batch size of 1–512")
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            config = json.loads(db.execute("SELECT config FROM settings").fetchone()[0])
            if config["strategy"] != self.strategy:
                raise ValueError("Chunk strategy mismatch")
            rows = db.execute("""SELECT c.id, c.payload FROM lookup l JOIN chunks c ON c.rowid=l.rowid
                                 WHERE ? IS NULL OR json_extract(c.payload,'$.paper_id')=?""",
                              (paper_id, paper_id))
            first = rows.fetchone()
            if not first:
                raise ValueError("No matching passages. Check the snapshot or use vector-delete.")
            self.ensure(create=True)
            self._existing(db, paper_id)
            pending = []
            uploaded = skipped = removed = 0
            for chunk_id, raw in chain([first], rows):
                # Phase 3 IDs include content, location, revision and chunk settings.
                key = str(uuid.uuid5(uuid.NAMESPACE_URL, "papermind:" + chunk_id))
                exists = db.execute("DELETE FROM remaining WHERE id=?", (key,)).rowcount
                if exists and not force:
                    skipped += 1
                    continue
                item = json.loads(raw)
                if item["parent_id"]:
                    parent = db.execute("SELECT payload FROM chunks WHERE id=?", (item["parent_id"],)).fetchone()
                    if not parent:
                        raise ValueError("Missing parent passage")
                    item["parent"] = json.loads(parent[0])
                item.update(embedding_model=self.encoder.spec.repo,
                            embedding_revision=self.encoder.spec.revision)
                pending.append((key, item))
                if len(pending) == batch_size:
                    self._upload(pending)
                    uploaded += len(pending)
                    pending.clear()
            if pending:
                self._upload(pending)
                uploaded += len(pending)
            # Never prune on an interrupted upload. The next run resumes by ID.
            stale = db.execute("SELECT id FROM remaining")
            while batch := stale.fetchmany(256):
                ids = [row[0] for row in batch]
                self.client.delete(self.name, points_selector=qm.PointIdsList(points=ids), wait=True)
                removed += len(ids)
            return dict(collection=self.name, embedded=uploaded, skipped=skipped, removed=removed)
