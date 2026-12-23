"""Extract page-local elements in unrotated PDF coordinates."""
import re
from collections import defaultdict
from dataclasses import dataclass

import pymupdf as pdf


@dataclass
class Element:
    page: int
    box: tuple
    text: str
    size: float = 0
    bold: bool = False
    group: int = -1
    rows: list | None = None
    spans: list | None = None

    def location(self):
        return {"page": self.page, "bbox": [round(n, 2) for n in self.box]}


def elements(page, warnings):
    number = page.number + 1
    items = []
    try:
        finder = page.find_tables()
        for table in finder.tables:
            if table.row_count < 2 or table.col_count < 2:
                continue
            # Some detectors split a gutter into an entirely empty column.
            raw = table.extract()
            columns = [col for col in zip(*raw) if any((cell or "").strip() for cell in col)]
            if len(columns) < 2:
                continue
            rows = [list(row) for row in zip(*columns)]
            text = "\n".join("\t".join(cell or "" for cell in row) for row in rows)
            if text.strip():
                items.append(Element(number, tuple(table.bbox), text, rows=rows))
    except Exception as exc:
        warnings.append(f"Page {number}: table detection failed ({exc})")

    tables = [pdf.Rect(item.box) for item in items]
    flags = pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            box = pdf.Rect(line["bbox"])
            center = (box.tl + box.br) / 2
            if any(center in rect for rect in tables):
                continue
            spans = line["spans"]
            text = "".join(s["text"] for s in spans).strip()
            if not text:
                continue
            dominant = max(spans, key=lambda s: len(s["text"].strip()))
            # Keep glyph positions for reconstructing superscripts and math runs.
            runs = [{"text": s["text"], "bbox": list(s["bbox"]), "font": s["font"],
                     "size": s["size"], "baseline": s["origin"][1]} for s in spans]
            items.append(Element(number, tuple(box), text, dominant["size"],
                                 bool(dominant["flags"] & pdf.TEXT_FONT_BOLD),
                                 block["number"], spans=runs))
    return items


def margins(pages):
    """Only suppress repeated short lines near the same edge, or folios."""
    seen = defaultdict(set)
    remove = set()
    keys = {}
    for width, height, items in pages:
        for item in items:
            x, y, right, bottom = item.box
            if item.rows or len(item.text) > 150:
                continue
            if bottom <= height * .09:
                edge = "top"
            elif y >= height * .91:
                edge = "bottom"
            else:
                continue
            if re.fullmatch(r"[-– ]*(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?[-– ]*", item.text, re.I):
                remove.add(id(item))
                continue
            key = (edge, round(y / height, 2), re.sub(r"\d+", "#", item.text.casefold()))
            seen[key].add(item.page)
            keys[id(item)] = key
    remove.update(identity for identity, key in keys.items()
                  if len(seen[key]) >= max(2, len(pages) * .4))
    return remove


def reading_order(items, width):
    """Use full-width lines as separators between runs of parallel columns."""
    mid = width / 2
    tolerance = width * .012
    left, right = [], []

    def flush():
        if left and right and min(left[-1].box[3], right[-1].box[3]) > max(left[0].box[1], right[0].box[1]):
            yield from left
            yield from right
        else:
            yield from sorted(left + right, key=lambda e: (e.box[1], e.box[0]))
        left.clear()
        right.clear()

    for item in sorted(items, key=lambda e: (e.box[1], e.box[0])):
        if item.box[2] <= mid + tolerance:
            left.append(item)
        elif item.box[0] >= mid - tolerance:
            right.append(item)
        else:
            yield from flush()
            yield item
    yield from flush()
