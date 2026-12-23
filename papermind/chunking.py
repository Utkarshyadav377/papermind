"""Token-bounded passages with source offsets into Phase 2 text blocks."""
import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, asdict
from functools import lru_cache


STRATEGIES = ("fixed", "recursive", "semantic", "section-aware", "parent-child")


@dataclass(frozen=True)
class Config:
    strategy: str = "section-aware"
    size: int = 350
    overlap: int = 50
    model_limit: int = 8192
    encoding: str = "cl100k_base"

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError("Unknown chunk strategy")
        if not 0 <= self.overlap < self.size <= self.model_limit:
            raise ValueError("Require 0 <= overlap < size <= model limit")


@lru_cache(maxsize=8)
def tokenizer(name):
    try:
        import tiktoken
    except ImportError as exc:
        raise ValueError("Install requirements.txt before chunking") from exc
    try:
        return tiktoken.get_encoding(name)
    except OSError as exc:
        raise ValueError(f"Cannot load {name} tokenizer vocabulary: {exc}") from exc


def topic_breaks(text):
    """Local latent semantic analysis of adjacent sentences in bounded batches."""
    import numpy as np

    starts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n\n+", text)]
    stops = set("and the for are this that from with was were into our has have".split())
    sentences = [Counter(w for w in re.findall(r"\b\w{3,}\b", text[a:b].casefold())
                         if w not in stops) for a, b in zip(starts, starts[1:] + [len(text)])]
    for base in range(0, len(sentences) - 1, 63):
        batch = sentences[base:base + 64]
        df = Counter(w for sentence in batch for w in sentence)
        terms = [w for w, _ in df.most_common(2048)]
        if not terms:
            continue
        matrix = np.array([[s[w] for w in terms] for s in batch], dtype=float)
        matrix *= 1 + np.log((1 + len(batch)) / (1 + np.array([df[w] for w in terms])))
        # Project onto a reduced topic space for longer sections.
        if min(matrix.shape) > 4:
            u, values, _ = np.linalg.svd(matrix, full_matrices=False)
            rank = min(16, len(values) // 2)
            matrix = u[:, :rank] * values[:rank]
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        for i, similarity in enumerate((matrix[1:] * matrix[:-1]).sum(axis=1), 1):
            if similarity < .20:
                yield starts[base + i]


def windows(text, config, strategy, size, overlap):
    """Yield half-open character spans. Never decode partial UTF-8 sequences."""
    encoder = tokenizer(config.encoding)
    ids = encoder.encode_ordinary(text)
    _, offsets = encoder.decode_with_offsets(ids)
    offsets.append(len(text))
    cuts = []
    if strategy != "fixed":
        if strategy == "semantic":
            cuts.append(list(topic_breaks(text)))
        if strategy == "section-aware":
            cuts.append([m.end() for m in re.finditer(r"\n\n+", text)])
        cuts.extend([[m.end() for m in re.finditer(pattern, text)]
                     for pattern in (r"\n+", r"(?<=[.!?])\s+", r"\s+")])
    start = previous = 0
    while start < len(text):
        token = bisect_right(offsets, start) - 1
        index = min(len(ids), token + size)
        end = offsets[index]
        # A new leading substring can tokenize differently at the cut.
        while end > start and len(encoder.encode_ordinary(text[start:end])) > size:
            index -= 1
            end = offsets[index]
        if end <= previous:
            if start < previous:
                start = previous
                continue
            raise ValueError("Token budget cannot fit a Unicode character")
        minimum = max(previous + 1, start + (end - start) // 2)
        for boundaries in cuts:
            if end == len(text) and (strategy != "semantic" or boundaries is not cuts[0]):
                break
            pos = bisect_right(boundaries, end) - 1
            lower = previous + 1 if strategy == "section-aware" and boundaries is cuts[0] else minimum
            if pos >= 0 and lower <= boundaries[pos] < len(text):
                candidate = boundaries[pos]
                if len(encoder.encode_ordinary(text[start:candidate])) <= size:
                    end = candidate
                    break
        if text[start:end].strip():
            yield start, end
        if end == len(text):
            break
        previous = end
        if overlap:
            chunk_ids = encoder.encode_ordinary(text[start:end])
            _, positions = encoder.decode_with_offsets(chunk_ids)
            offset = positions[-overlap] if len(positions) > overlap else 0
            candidate = start + offset if offset else end
            if strategy != "fixed":
                # Prefer whole sentences in the overlap, then fall back to a word.
                for boundaries in cuts[-2:]:
                    pos = bisect_left(boundaries, candidate)
                    if pos < len(boundaries) and boundaries[pos] < end:
                        candidate = boundaries[pos]
                        break
            start = candidate
        else:
            start = end


def sections(node, path=()):
    if node["blocks"]:
        yield path, node["blocks"]
    for child in node["sections"]:
        yield from sections(child, path + (child["heading"],))


def passages(document, paper, config):
    """Parents provide context only. All searchable passages obey the token limit."""
    encoder = tokenizer(config.encoding)
    base = {k: paper[k] for k in ("paper_id", "version", "year", "source_url")}
    base.update(title=document["title"], strategy=config.strategy)
    for number, (path, blocks) in enumerate(sections(document)):
        separator = "\n\n" if config.strategy in ("section-aware", "parent-child") else "\n"
        parts = [b["text"] for b in blocks]
        text = separator.join(parts)
        ranges = []
        pos = 0
        for part in parts:
            ranges.append((pos, pos + len(part)))
            pos += len(part) + len(separator)

        ends = [right for _, right in ranges]

        def record(a, b, role, parent=None):
            locations = []
            for idx in range(bisect_right(ends, a), len(ranges)):
                left, right = ranges[idx]
                if left >= b:
                    break
                if right <= a or right == left:
                    continue
                block = blocks[idx]
                locations.append(dict(page=block["page"], bbox=block["bbox"], type=block["type"],
                                      block=idx, start=max(0, a-left), end=min(b, right)-left))
            content = text[a:b]
            identity = [base, asdict(config), number, path, role, parent, a, b, content, locations]
            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            return dict(base, chunk_id=key, role=role, parent_id=parent, section_index=number,
                        section=path[-1] if path else "Front matter", section_path=list(path),
                        page_start=locations[0]["page"], page_end=locations[-1]["page"],
                        locations=locations, text=content, token_count=len(encoder.encode_ordinary(content)))

        if config.strategy == "parent-child":
            for a, b in windows(text, config, "section-aware", config.size * 3, 0):
                parent = record(a, b, "parent")
                yield parent
                for x, y in windows(text[a:b], config, "recursive", config.size, config.overlap):
                    yield record(a + x, a + y, "child", parent["chunk_id"])
        else:
            for a, b in windows(text, config, config.strategy, config.size, config.overlap):
                yield record(a, b, "passage")
