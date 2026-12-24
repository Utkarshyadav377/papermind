"""Build a section tree while keeping all content in page-local blocks."""
import re
from collections import Counter

import pymupdf as pdf

from .layout import elements, margins, reading_order

SCHEMA = 1
CAPTION = re.compile(r"^(?:fig(?:ure)?\.?|table)\s+(?:[A-Z]?\d+(?:\.\d+)*|[IVX]+)\b", re.I)
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*|[IVX]+|[A-Z](?:\.\d+)*)([.)]?)\s+([A-ZÀ-Ža-z].*)$")
KNOWN = re.compile(
    r"abstract|introduction|related work|background|methods?|methodology|experiments?|"
    r"results(?: and discussion)?|evaluation|limitations?|discussion|conclusions?|"
    r"acknowledg[e]?ments?|references|bibliography|works cited|appendix(?:\s+.*)?", re.I)
BIB = {"references", "bibliography", "works cited"}


def heading(item, body_size):
    text = item.text.strip().rstrip(":")
    if len(text) > 110 or text.endswith((".", "!", "?")):
        return None
    match = NUMBERED.match(text)
    label = match[3] if match else text
    prominent = item.bold or item.size >= body_size * 1.12
    if match and (prominent or KNOWN.fullmatch(label) or match[1][0].isdigit()):
        return match[1].count(".") + 1, label
    if KNOWN.fullmatch(text) or (prominent and len(text.split()) <= 10):
        return 1, text
    return None


def classify(item):
    if item.rows:
        return "table"
    if CAPTION.match(item.text):
        return "caption"
    if re.search(r"[=∑∫≈≤≥∂∇]", item.text) and len(item.text.split()) < 18:
        return "equation"
    return "text"


def structure(items, title):
    sizes = Counter()
    for item in items:
        if not item.rows:
            sizes[round(item.size, 1)] += len(item.text)
    body = sizes.most_common(1)[0][0] if sizes else 11
    candidates = [i for i in items if i.page == 1 and not i.rows and not CAPTION.match(i.text)]
    first = max(candidates[:12], key=lambda i: i.size, default=None)
    title_lines = []
    if first and not KNOWN.fullmatch(first.text) and not re.match(r"^\d+[. ]", first.text):
        if first.size > body * 1.18 or (title and first.text.casefold() == title.casefold()):
            title_lines = [i for i in candidates if i.group == first.group and abs(i.size - first.size) < 1]
    result = {"title": title or " ".join(i.text for i in title_lines),
              "title_locations": [i.location() for i in title_lines],
              "blocks": [], "sections": [], "references": []}
    stack = []
    bibliography = False
    previous = None
    for item in items:
        if item in title_lines:
            continue
        kind = classify(item)
        section = heading(item, body) if kind == "text" else None
        if section and (not bibliography or section[1].lower().startswith("appendix")):
            level, label = section
            bibliography = label.casefold() in BIB
            if bibliography:
                stack.clear()
                result["references_heading"] = {"text": item.text, **item.location()}
            else:
                while stack and stack[-1]["level"] >= level:
                    stack.pop()
                node = {"heading": item.text, "level": level, **item.location(),
                        "blocks": [], "sections": []}
                (stack[-1] if stack else result)["sections"].append(node)
                stack.append(node)
            previous = None
            continue
        target = result["references"] if bibliography else (stack[-1] if stack else result)["blocks"]
        # Merge wrapped lines within a PDF text block, never across columns or pages.
        if (previous and kind == "text" and previous.page == item.page
                and previous.group == item.group and item.box[1] > previous.box[1]
                and item.box[0] < previous.box[2] and item.box[2] > previous.box[0]
                and target[-1]["type"] in ("text", "caption")):
            block = target[-1]
            block["text"] += " " + item.text
            block["bbox"] = list(pdf.Rect(block["bbox"]) | pdf.Rect(item.box))
            if "spans" in block or len(item.spans) > 1:
                block.setdefault("spans", previous.spans.copy()).extend(item.spans)
        else:
            block = {"type": kind, "text": item.text, **item.location()}
            if item.rows:
                block["rows"] = item.rows
            elif kind == "equation" or len(item.spans) > 1:
                block["spans"] = item.spans.copy()
            target.append(block)
        previous = item
    return result


def parse_pdf(path, title=None):
    warnings = []
    pages = []
    with pdf.open(path) as doc:
        if not doc.is_pdf or doc.needs_pass or not len(doc):
            raise ValueError("Expected a nonempty, unlocked PDF")
        for page in doc:
            try:
                items = elements(page, warnings)
            except Exception as exc:
                warnings.append(f"Page {page.number + 1}: extraction failed ({exc})")
                items = []
            pages.append((page.cropbox.width, page.cropbox.height, items))
    remove = margins(pages)
    ordered = []
    locations = []
    for index, (width, height, items) in enumerate(pages, 1):
        content = list(reading_order([i for i in items if id(i) not in remove], width))
        text = "".join(i.text for i in content)
        if not text.strip():
            warnings.append(f"Page {index}: no extractable text, may need OCR")
        elif text.count("\ufffd") / len(text) > .02:
            warnings.append(f"Page {index}: excessive unmapped characters")
        locations.append(dict(page=index, width=width, height=height))
        ordered.extend(content)
    if not any(c.isalnum() for i in ordered for c in i.text):
        raise ValueError("No readable text in PDF, may need OCR")
    result = structure(ordered, title)
    return dict(schema_version=SCHEMA, pages=locations, warnings=warnings, **result)
