import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from papermind.arxiv import Client, FetchError, parse_feed, query, save_pdf
from papermind.pipeline import collect, connect, download, permissions, records


def feed(version=1, day=10):
    return f"""<feed xmlns="http://www.w3.org/2005/Atom"
        xmlns:a="http://arxiv.org/schemas/atom" xmlns:o="http://a9.com/-/spec/opensearch/1.1/">
        <o:totalResults>1</o:totalResults>
        <entry><id>http://arxiv.org/abs/2106.09685v{version}</id>
        <title>LoRA: Low-Rank
        Adaptation</title><summary>Abstract</summary>
        <published>2021-06-17T00:00:00Z</published>
        <updated>2022-01-{day:02}T00:00:00Z</updated>
        <author><name>Edward J. Hu</name></author><author><name>Yelong Shen</name></author>
        <a:primary_category term="cs.CL"/><category term="cs.CL"/></entry></feed>""".encode()


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = connect(self.root)
        self.addCleanup(self.db.close)
        self.client = Mock()

    def ingest(self, version=1, day=10):
        self.client.page.return_value = parse_feed(feed(version, day))
        collect(self.db, self.client, "cat:cs.CL", 100)

    def test_metadata(self):
        self.assertEqual(query("language models", "cs.CL"), 'all:"language models" AND cat:cs.CL')
        self.ingest()
        paper, = records(self.db)
        self.assertEqual(paper["authors"], ["Edward J. Hu", "Yelong Shen"])
        self.assertEqual(paper["year"], 2021)
        self.assertEqual(paper["title"], "LoRA: Low-Rank Adaptation")
        self.assertEqual(paper["source_url"], "https://arxiv.org/abs/2106.09685")
        self.assertEqual(paper["processing_status"], "metadata_only")

    def test_revision_and_duplicate(self):
        for v in (1, 1, 10, 2):
            self.ingest(v)
        self.assertEqual([p["version"] for p in records(self.db)], ["v10"])
        self.assertEqual(len(list(records(self.db, True))), 3)

    def test_checkpoint_failure_and_overlap(self):
        self.ingest()
        _, newer = parse_feed(feed(2, 12))
        _, older = parse_feed(feed(1, 8))
        self.client.page.side_effect = [(2, newer), (2, [])]
        with self.assertRaises(FetchError):
            collect(self.db, self.client, "cat:cs.CL", 1)
        self.assertTrue(self.db.execute("SELECT newest FROM checkpoints").fetchone()[0].startswith("2022-01-10"))
        self.client.page.side_effect = [(3, newer), (3, older)]
        collect(self.db, self.client, "cat:cs.CL", 1)
        self.assertEqual(self.client.page.call_args.args[1], 1)
        self.assertTrue(self.db.execute("SELECT newest FROM checkpoints").fetchone()[0].startswith("2022-01-12"))

    def test_approval_and_retry(self):
        self.ingest()
        allowed = {"2106.09685v1"}
        download(self.db, self.client, self.root, {"2106.09685v2"})
        self.client.download.assert_not_called()
        self.client.download.side_effect = FetchError("timeout")
        with self.assertLogs(level="ERROR"):
            self.assertEqual(download(self.db, self.client, self.root, allowed), 1)
        self.assertEqual(next(records(self.db))["last_error"], "timeout")
        self.client.download.side_effect = lambda key, path: path.touch()
        download(self.db, self.client, self.root, allowed)
        self.ingest()
        download(self.db, self.client, self.root, allowed)
        paper = next(records(self.db))
        self.assertEqual(paper["processing_status"], "completed")
        self.assertEqual(paper["attempts"], 2)
        self.assertEqual(self.client.download.call_count, 2)

    def test_permissions(self):
        path = self.root / "permissions"
        path.write_text("hep-th/9901001v2 # allowed\n")
        self.assertEqual(permissions(path), {"hep-th/9901001v2"})
        path.write_text("2106.09685")
        with self.assertRaises(ValueError):
            permissions(path)

    def test_atomic_download(self):
        dest = self.root / "test.pdf"
        for data in (b"<html>", b"%PDF-1.5", b"%PDF-1.5\n%%EOF"):
            response = io.BytesIO(data)
            response.headers = {"Content-Length": str(len(data))}
            if data.endswith(b"%%EOF"):
                save_pdf(response, dest)
                self.assertEqual(dest.read_bytes(), data)
            else:
                with self.assertRaises(ValueError):
                    save_pdf(response, dest)
                self.assertFalse(dest.exists())

    @patch("papermind.arxiv.time.sleep")
    @patch("papermind.arxiv.urllib.request.OpenerDirector.open")
    def test_throttle(self, opener, sleep):
        opener.side_effect = [HTTPError("url", 429, "busy", {"Retry-After": "12"}, None),
                              io.BytesIO(feed()), io.BytesIO(feed())]
        client = Client(self.db, "test")
        with self.assertLogs(level="WARNING"):
            client.page("cat:cs.CL", 0, 1)
        client.page("cat:cs.CL", 0, 1)
        self.assertGreater(sleep.call_args_list[1].args[0], 11)
        self.assertGreater(sleep.call_args.args[0], 3)

    @patch("papermind.arxiv.time.sleep")
    @patch("papermind.arxiv.urllib.request.OpenerDirector.open", side_effect=TimeoutError())
    def test_bounded_retries(self, opener, sleep):
        with self.assertLogs(level="WARNING"), self.assertRaises(FetchError):
            Client(self.db, "test").page("cat:cs.CL", 0, 1)
        self.assertEqual(opener.call_count, 4)
