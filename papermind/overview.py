"""Extract a short, traceable overview from the selected paper's own prose."""
import json
import re

from . import rag


def requested(question):
    text = " ".join(re.findall(r"\w+", question.casefold()))
    paper = r"(?:(?:this|the|selected|this selected) )?(?:paper|study|article|work|research|document)"
    topic = r"(?:the )?(?:(?:main|central|core|key|basic) )?(?:ideas?|contributions?|purpose|overview|summary|approach|concept)"
    return bool(re.fullmatch(
        rf"(?:(?:can|could|would) you )?(?:please )?(?:"
        rf"(?:briefly )?(?:summari[sz]e|explain|describe) {paper}|"
        rf"what(?: is| s) {paper} about|"
        rf"(?:(?:what is|what s|explain|describe|give me|give|provide|tell me) )?"
        rf"(?:an? )?{topic}(?: (?:of|behind|in|for) {paper})?|"
        rf"what does {paper} (?:propose|do|contribute))"
        rf"(?: in (?:simple terms|simple words|brief))?", text))


def extract(db, paper_id):
    rows = db.execute("""
        SELECT payload FROM chunks WHERE json_extract(payload,'$.paper_id')=?
        ORDER BY rowid
    """, (paper_id,))
    best = None
    for row, in rows:
        hit = json.loads(row)
        heading = hit["section"].casefold()
        if re.search(r"related work|background|references|acknowledg|appendix", heading):
            continue
        priority = 5 if "abstract" in heading else 4 if "conclu" in heading else 2 if "intro" in heading else 0
        title = rag.terms(hit["title"])
        lines = [rag.normalize(s) for s in rag.sentences(hit["text"])]
        for i, line in enumerate(lines):
            # Start at a complete sentence that introduces this work, not a
            # passage boundary in the middle of a previous sentence.
            if not line[0].isupper() or not line.endswith((".", "!", "?")) or len(line) < 35:
                continue
            proposal = re.search(r"\b(?:we|this (?:paper|work|study)) (?:have )?"
                                 r"(?:propos|present|introduc|develop|investigat|explor|address|demonstrat|show|study)", line, re.I)
            if not priority and not proposal:
                continue
            score = priority + 5 * bool(proposal) + min(5, len(title & rag.terms(line)))
            if best and best[0] >= score:
                continue
            quotes = []
            for part in lines[i:i+3]:
                if not part.endswith((".", "!", "?")) or len(part) < 8 or len(" ".join(quotes + [part])) > 850:
                    break
                if not quotes or part not in quotes:
                    quotes.append(part)
            if quotes:
                best = (score, hit, quotes)
    if not best:
        return None
    _, hit, quotes = best
    citations = []
    for quote in quotes:
        checked = rag.validate(quote, [hit])
        if checked["abstained"] or checked["citations"][0]["quote"] != quote:
            break
        citations.append(checked["citations"][0])
    if not citations:
        return None
    return hit, dict(answer=" ".join(c["quote"] for c in citations), citations=citations,
                     abstained=False, extractive=True, context_ids=[hit["chunk_id"]],
                     context_count=1, retrieved=1, prompt_tokens=0)
