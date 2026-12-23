"""Deterministic synthetic inputs. No arXiv network calls or private documents."""
import pymupdf as pdf

from papermind.arxiv import parse_feed


class Replay:
    def __init__(self, count):
        self.count = count
        self.pages = {}
        for start in range(0, count, 100):
            entries = "".join(self.entry(i) for i in range(start, min(start + 100, count)))
            self.pages[start] = f"""<feed xmlns="http://www.w3.org/2005/Atom"
                xmlns:a="http://arxiv.org/schemas/atom"
                xmlns:o="http://a9.com/-/spec/opensearch/1.1/">
                <o:totalResults>{count}</o:totalResults>{entries}</feed>""".encode()

    @staticmethod
    def entry(index):
        return f"""<entry><id>https://arxiv.org/abs/2401.{index:05}v1</id>
            <title>Synthetic retrieval experiment {index}</title>
            <author><name>Test Author</name></author>
            <summary>Comparing retrieval methods on generated examples.</summary>
            <a:primary_category term="cs.IR"/><category term="cs.IR"/>
            <published>2024-01-01T00:00:00Z</published>
            <updated>2024-01-02T00:00:00Z</updated></entry>"""

    def page(self, search, start, size):
        return parse_feed(self.pages[start])


def headings(index):
    return ["1 Introduction", "2 " + ("Methodology" if index % 2 else "Experiments"), "3 Results"]


def generate(path, index, revision):
    with pdf.open() as doc:
        for number, heading in enumerate(headings(index), 1):
            page = doc.new_page(width=600, height=800)
            page.insert_text((40, 25), "Synthetic proceedings", fontsize=9)
            page.insert_text((275, 780), f"Page {number}", fontsize=9)
            if number == 1:
                page.insert_text((110, 85), f"Synthetic retrieval experiment {index}", fontsize=20)
            page.insert_text((40, 120), heading, fontsize=14)
            columns = [320, 40] if index % 2 else [40]
            for x in columns:
                for row in range(20 + index % 5):
                    text = f"Sample {index}.{revision} at column {x} and line {row}."
                    page.insert_text((x, 150 + row * 18), text, fontsize=10)
            if number == 3:
                page.insert_text((40, 640), "References", fontsize=14)
                page.insert_text((40, 665), "[1] Example citation.", fontsize=10)
        doc.save(path)
