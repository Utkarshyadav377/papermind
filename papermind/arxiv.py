"""Serial arXiv client and Atom decoding."""
import email.utils
import http.client
import logging
import os
import random
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://export.arxiv.org"
VERSION = re.compile(r"(\d{4}\.\d{4,5}|[a-zA-Z][a-zA-Z.-]*/\d{7})v([1-9]\d*)")
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
MAX_PDF = 64 * 1024**2


class FetchError(Exception):
    pass


def query(topic, category):
    parts = []
    if topic:
        if '"' in topic or not topic.strip() or not topic.isprintable():
            raise ValueError("Use a plain topic without double quotes")
        parts.append(f'all:"{topic.strip()}"')
    if category:
        if not re.fullmatch(r"[A-Za-z][A-Za-z.-]*", category):
            raise ValueError("Invalid category")
        parts.append(f"cat:{category}")
    if not parts:
        raise ValueError("Specify --topic or --category")
    return " AND ".join(parts)


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Missing timezone")
    return dt.astimezone(timezone.utc).isoformat()


def parse_feed(data):
    if b"<!DOCTYPE" in data.upper():
        raise ValueError("Unexpected DTD")
    root = ET.fromstring(data)
    if root.tag != ATOM + "feed":
        raise ValueError("Expected Atom feed")
    papers = []
    for entry in root.findall(ATOM + "entry"):
        def field(name):
            value = " ".join(entry.findtext(ATOM + name, "").split())
            if not value:
                raise ValueError(f"Missing {name}")
            return value

        match = VERSION.fullmatch(urllib.parse.urlsplit(field("id")).path.removeprefix("/abs/"))
        if not match:
            raise ValueError(f"Unexpected arXiv entry: {field('title')[:200]}")
        pid, revision = match.groups()
        published = timestamp(field("published"))
        authors = [" ".join(a.findtext(ATOM + "name", "").split())
                   for a in entry.findall(ATOM + "author")]
        primary = entry.find(ARXIV + "primary_category")
        if not authors or not all(authors) or primary is None or not primary.get("term"):
            raise ValueError(f"Incomplete metadata for {pid}")
        papers.append(dict(paper_id=pid, version="v" + revision, title=field("title"),
                           authors=authors, year=int(published[:4]), category=primary.get("term"),
                           categories=[c.get("term") for c in entry.findall(ATOM + "category")],
                           abstract=field("summary"), published=published,
                           updated=timestamp(field("updated")), source_url=f"https://arxiv.org/abs/{pid}"))
    total = int(root.findtext("{*}totalResults", "-1"))
    if total < 0:
        raise ValueError("Missing totalResults")
    return total, papers


def retry_seconds(value):
    if not value:
        return 0
    if value.isdigit():
        return int(value)
    try:
        return max(0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return 0


class Redirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, throttle):
        self.throttle = throttle

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        if target.scheme != "https" or target.netloc not in ("arxiv.org", "export.arxiv.org"):
            raise FetchError("Unexpected redirect outside arXiv")
        request = super().redirect_request(req, fp, code, msg, headers, newurl)
        self.throttle()
        return request


class Client:
    def __init__(self, db, contact):
        self.db = db
        self.agent = f"PaperMind/1.0 ({contact})"
        self.opener = urllib.request.build_opener(Redirects(self.throttle))

    def throttle(self):
        due = self.db.execute("SELECT next_request FROM throttle").fetchone()[0]
        time.sleep(max(0, due - time.time()))
        with self.db:
            self.db.execute("UPDATE throttle SET next_request=?", (time.time() + 3.1,))

    def request(self, url, consume):
        for attempt in range(4):
            self.throttle()
            req = urllib.request.Request(url, headers={"User-Agent": self.agent})
            delay = 0
            try:
                with self.opener.open(req, timeout=30) as response:
                    return consume(response)
            except urllib.error.HTTPError as exc:
                exc.close()
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise FetchError(str(exc)) from exc
                delay = retry_seconds(exc.headers.get("Retry-After"))
                error = exc
            except (OSError, http.client.HTTPException, ET.ParseError, ValueError) as exc:
                error = exc
            delay = max(delay, 4 * 2**attempt + random.random())
            with self.db:
                self.db.execute("UPDATE throttle SET next_request=?", (time.time() + delay,))
            if attempt == 3:
                raise FetchError(str(error)) from error
            logging.warning("Retrying %s in %.1fs after %s", url, delay, error)

    def page(self, search, start, size):
        params = urllib.parse.urlencode(dict(search_query=search, start=start, max_results=size,
                                             sortBy="lastUpdatedDate", sortOrder="descending"))
        return self.request(BASE + "/api/query?" + params, lambda r: parse_feed(r.read(8 * 1024**2)))

    def download(self, key, path):
        if not VERSION.fullmatch(key):
            raise ValueError("Invalid version")
        self.request(BASE + "/pdf/" + key, lambda r: save_pdf(r, path))


def save_pdf(response, path: Path):
    length = int(response.headers.get("Content-Length", -1))
    if length > MAX_PDF:
        raise FetchError("PDF exceeds size limit")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            size = 0
            tail = b""
            while block := response.read(65536):
                if not size and not block.startswith(b"%PDF-"):
                    raise ValueError("Invalid PDF header")
                size += len(block)
                if size > MAX_PDF:
                    raise FetchError("PDF exceeds size limit")
                f.write(block)
                tail = (tail + block)[-2048:]
            if (length >= 0 and size != length) or b"%%EOF" not in tail:
                raise ValueError("Incomplete PDF")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
