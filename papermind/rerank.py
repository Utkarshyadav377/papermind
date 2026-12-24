"""Local cross-encoder inference and evidence selection for hybrid retrieval."""
import json
import math
from functools import cached_property

from . import hybrid

MODELS = {
    "minilm": ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
    "bge-base": ("BAAI/bge-reranker-base", "2cfc18c9415c912f9d8155881c133215df768a70"),
    "bge-m3": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
}


def calibrated_threshold(path, name):
    """Only accept cutoffs from the same model and weights."""
    try:
        profile = json.loads(path.read_text())["models"][name]
        threshold = profile["threshold"]
        if ((profile["repo"], profile["revision"]) == MODELS[name]
                and type(threshold) in (int, float) and math.isfinite(threshold)):
            return threshold
    except (KeyError, TypeError, json.JSONDecodeError):
        pass
    raise ValueError(f"Missing or incompatible calibration for {name}")


class CrossEncoder:
    def __init__(self, name="minilm", device=None):
        self.name = name
        self.repo, self.revision = MODELS[name]
        self.device = device

    @cached_property
    def components(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        device = self.device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        options = dict(revision=self.revision, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(self.repo, **options)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.repo, **options, use_safetensors=True,
            dtype=torch.float32 if device == "cpu" else torch.float16)
        return tokenizer, model.to(device).eval()

    def score(self, query, texts):
        import torch
        tokenizer, model = self.components
        query_length = len(tokenizer.encode(query, add_special_tokens=False))
        if query_length + tokenizer.num_special_tokens_to_add(pair=True) >= 512:
            raise ValueError("Shorten the question to leave room for passage tokens")
        scores = []
        with torch.inference_mode():
            for start in range(0, len(texts), 8):
                batch = texts[start:start+8]
                inputs = tokenizer([query]*len(batch), batch, padding=True, truncation="only_second",
                                   max_length=512, return_tensors="pt").to(model.device)
                scores.extend(model(**inputs).logits.flatten().float().cpu().tolist())
        return scores


def rerank(query, hits, encoder):
    """Keep original ranks and scores. Break equal logits by fused order."""
    unique = []
    seen = set()
    for rank, hit in enumerate(hits, 1):
        key = " ".join(hit["text"].split())
        if key and key not in seen:
            seen.add(key)
            unique.append(dict(hit, hybrid_rank=rank, hybrid_score=hit["score"]))
    if not unique:
        return []
    values = encoder.score(query, [hit["text"] for hit in unique])
    for hit, score in zip(unique, values, strict=True):
        if not math.isfinite(score):
            raise ValueError("Non-finite reranker score")
        hit.update(score=score, reranker=encoder.name)
    return sorted(unique, key=lambda hit: -hit["score"])


def rerank_with_titles(query, hits, encoder):
    """Use paper titles for scoring while preserving the text used for citations."""
    texts = {h["chunk_id"]: h["text"] for h in hits}
    pairs = [dict(h, text=h["title"] + "\n" + h["text"]) for h in hits]
    ranked = rerank(query, pairs, encoder)
    for hit in ranked:
        hit["text"] = texts[hit["chunk_id"]]
    return ranked


def candidates(db, index, question, encoder, *, rerank_titles=False, **filters):
    hits = hybrid.search(db, index, question, **filters)
    scorer = rerank_with_titles if rerank_titles else rerank
    return scorer(question, hits, encoder)


def select(hits, limit=5, *, threshold=None, per_paper=2, expand=False, fits=None):
    """Prefer diverse sources, then backfill. Test each complete prompt before accepting."""
    if not 1 <= limit <= hybrid.LIMIT or per_paper < 1:
        raise ValueError("Use 1–20 results and a positive per-paper preference")
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("Supply a finite reranker logit threshold")
    chosen, deferred, counts = [], [], {}
    seen, parents = set(), set()

    def add(hit):
        pid = hit["paper_id"]
        parent = hit.get("parent") if expand else None
        if parent and parent["chunk_id"] in parents:
            return
        options = []
        if parent and parent["chunk_id"] not in {s.get("parent_id") for s in chosen}:
            if (parent["chunk_id"] != hit["parent_id"] or parent["paper_id"] != pid
                    or parent["version"] != hit["version"]):
                raise ValueError("Parent passage does not match the ranked child")
            expanded = dict(parent, child_id=hit["chunk_id"])
            for key in ("score", "reranker", "hybrid_rank", "hybrid_score", "retrieval"):
                if key in hit:
                    expanded[key] = hit[key]
            options.append(expanded)
        options.append(hit)
        for item in options:
            key = " ".join(item["text"].split())
            if not key or key in seen or (fits and not fits(chosen + [item])):
                continue
            seen.add(key)
            if item is not hit:
                parents.add(parent["chunk_id"])
            chosen.append(item)
            counts[pid] = counts.get(pid, 0) + 1
            break

    for hit in hits:
        if threshold is not None and hit["score"] < threshold:
            continue
        if counts.get(hit["paper_id"], 0) >= per_paper:
            deferred.append(hit)
        else:
            add(hit)
        if len(chosen) == limit:
            return chosen
    for hit in deferred:
        add(hit)
        if len(chosen) == limit:
            break
    return chosen
