"""Resolve original PaperMind annotations against checksum-pinned QASPER paragraphs."""
import csv
import json
from collections import Counter
from pathlib import Path

from . import qasper

ROOT = Path(__file__).parent / "evalset"
PAPERS = dict(zip("abcdefghijklmnopqrst", """
1909.11687 1804.05918 1604.03114 1801.07887 1710.04203
1612.08205 2002.12612 2001.07820 2003.08385 2002.01207
1808.10059 2002.12699 1809.05807 2004.02143 1806.06571
1906.00424 1909.00871 2004.02401 1906.05685 1802.08969
""".split(), strict=True))
COUNTS = dict(factual=20, conceptual=15, mathematical=10, comparison=15, multi_hop=10,
              experimental=10, unanswerable=10, ambiguous=5, adversarial=5)


def corpus(split):
    papers = qasper.load(qasper.ROOT, split)
    for alias, pid in PAPERS.items():
        if (alias <= "j") != (split == "dev"):
            continue
        paper = papers[pid]
        sections = []
        for section in paper["full_text"]:
            for p in section["paragraphs"]:
                if p.strip():
                    block = dict(page=None, bbox=None, type="text", text=qasper.normalize(p))
                    sections.append(dict(heading=section["section_name"] or "Untitled",
                                         blocks=[block], sections=[]))
        yield (dict(title=paper["title"], sections=sections, blocks=[]),
               dict(paper_id=pid, version="qasper-v0.3", year=None,
                    source_url=f"https://arxiv.org/abs/{pid}"))


def entries(split, sources):
    docs = {meta["paper_id"]: doc for doc, meta in sources}
    rows = []
    with (ROOT / f"{split}.tsv").open() as f:
        for i, (category, refs, question, answer) in enumerate(csv.reader(f, delimiter="\t"), 1):
            citations, passages, papers = [], [], []
            for ref in refs.split():
                pid = PAPERS[ref[0]]
                doc = docs[pid]
                if pid not in papers:
                    papers.append(pid)
                if ref[1:] == "-":
                    continue
                n = int(ref[1:])
                section = doc["sections"][n]
                key = f"{pid}#p{n}"
                citations.append(key)
                passages.append(dict(id=key, paper_id=pid, title=doc["title"], section=section["heading"],
                                     paragraph=n, text=section["blocks"][0]["text"]))
            if (not question.strip() or not answer.strip() or not papers
                    or len(set(citations)) != len(citations)
                    or (category in ("ambiguous", "unanswerable")) != (answer == "UNKNOWN")
                    or bool(citations) == (answer == "UNKNOWN")
                    or (category == "comparison" and len(papers) != 2)
                    or (category == "multi_hop" and len(citations) < 2)):
                raise ValueError(f"Invalid {split} row {i}")
            rows.append(dict(id=f"{split}-{i:03d}", category=category, question=question,
                             reference_answer=answer, paper_ids=papers, supporting_passages=passages,
                             expected_citations=citations, review_status="pending_human_review"))
    if Counter(r["category"] for r in rows) != COUNTS or len({r["question"] for r in rows}) != len(rows):
        raise ValueError(f"Invalid {split} counts or duplicate question")
    return rows


def export(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        rows = entries(split, list(corpus(split)))
        with (folder / f"{split}.jsonl").open("w") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == "__main__":
    export(Path("data/eval"))
