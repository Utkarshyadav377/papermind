"""Fuse BM25 and cosine results using reciprocal rank fusion (RRF)."""
from .passages import search as lexical_search


CANDIDATES = 30
LIMIT = 20
RRF_K = 60


def fuse(lexical, dense, limit=LIMIT, k=RRF_K):
    if not 1 <= limit <= 100 or k < 1:
        raise ValueError("Use a limit of 1–100 and a positive RRF constant")
    results = {}
    for name, hits in (("cosine", dense), ("bm25", lexical)):
        for rank, hit in enumerate(hits, 1):
            key = hit["chunk_id"]
            if key not in results:
                results[key] = dict(hit, score=0.0, retrieval={})
            result = results[key]
            if name in result["retrieval"]:
                continue
            result["retrieval"][name] = {"rank": rank, "score": hit["score"]}
            result["score"] += 1 / (k + rank)
    return sorted(results.values(), key=lambda r: (-r["score"], r["chunk_id"]))[:limit]


def search(db, index, query, limit=LIMIT, candidates=CANDIDATES, k=RRF_K, **filters):
    if not 1 <= limit <= candidates <= 100 or k < 1:
        raise ValueError("Require 1 <= limit <= candidates <= 100 and a positive RRF constant")
    lexical = list(lexical_search(db, query, candidates, **filters))
    dense = index.search(query, candidates, **filters)
    # An interrupted sync can leave vectors from an older revision. Never
    # return those passages after the SQLite snapshot has been replaced.
    if dense:
        marks = ",".join("?" for _ in dense)
        current = {row[0] for row in db.execute(
            f"SELECT id FROM chunks WHERE id IN ({marks})", [h["chunk_id"] for h in dense])}
        dense = [hit for hit in dense if hit["chunk_id"] in current]
    return fuse(lexical, dense, limit, k)
