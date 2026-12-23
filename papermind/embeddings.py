"""Versioned dense encoders shared by passage indexing and semantic queries."""
from dataclasses import dataclass
from functools import cached_property



@dataclass(frozen=True)
class Model:
    repo: str
    revision: str
    dimension: int
    query_prefix: str = ""
    passage_prefix: str = ""


INSTRUCTION = "Represent this sentence for searching relevant passages: "
MODELS = {
    "bge-small": Model("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 384, INSTRUCTION),
    "minilm": Model("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", 384),
    "bge-base": Model("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", 768, INSTRUCTION),
    "e5-base": Model("intfloat/e5-base-v2", "f52bf8ec8c7124536f0efb74aca902b2995e5bcd", 768, "query: ", "passage: "),
    "bge-m3": Model("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 1024),
}


class Encoder:
    def __init__(self, name, device=None):
        self.name = name
        self.spec = MODELS[name]
        self.device = device

    @cached_property
    def model(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ValueError("Install requirements-vectors.txt to run neural inference") from exc
        model = SentenceTransformer(self.spec.repo, revision=self.spec.revision,
                                    device=self.device, trust_remote_code=False)
        if model.get_embedding_dimension() != self.spec.dimension:
            raise ValueError("Unexpected embedding dimension for pinned model")
        return model

    def encode(self, texts, *, query=False):
        import numpy as np

        prefix = self.spec.query_prefix if query else self.spec.passage_prefix
        inputs = [prefix + text for text in texts]
        tokens = self.model.tokenizer(inputs, truncation=False, padding=False)["input_ids"]
        longest = max(map(len, tokens))
        limit = self.model.max_seq_length
        if longest > limit:
            action = "Shorten the query" if query else "Rebuild with a smaller chunk --size"
            raise ValueError(f"{self.name} input has {longest} tokens, limit is {limit}. {action}.")
        vectors = self.model.encode(inputs, batch_size=len(inputs), normalize_embeddings=True,
                                    show_progress_bar=False, convert_to_numpy=True, prompt="")
        if (vectors.shape != (len(inputs), self.spec.dimension) or not np.isfinite(vectors).all()
                or np.any(np.linalg.norm(vectors, axis=1) == 0)):
            raise ValueError("Invalid embedding batch")
        return vectors.tolist()
