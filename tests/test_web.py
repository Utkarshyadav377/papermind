import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from time import sleep
from unittest.mock import Mock

from papermind.chunking import Config
from papermind.passages import build
from papermind.web import Query, ResponseCache, create_app
from fastapi.testclient import TestClient


class CacheTests(unittest.TestCase):
    def test_lru_expiry_and_failure(self):
        clock = Mock(return_value=0)
        cache = ResponseCache(2, 10, clock)
        compute = Mock(side_effect=lambda key: key)
        for key in ("a", "b", "a", "c"):
            cache.resolve(key, compute)
        self.assertEqual(cache.resolve("b", compute), ("b", False))
        clock.return_value = 10
        self.assertEqual(cache.resolve("c", compute), ("c", False))
        self.assertEqual(len(cache.entries), 2)
        with self.assertRaises(RuntimeError):
            cache.resolve("error", Mock(side_effect=RuntimeError()))
        self.assertFalse(cache.resolve("error", compute)[1])

    def test_concurrent_requests_and_filter_isolation(self):
        cache = ResponseCache()
        def compute(key):
            sleep(.01)
            return key
        key = Query(question="test")
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: cache.resolve(key, compute), range(4)))
        self.assertEqual(sum(hit for _, hit in results), 3)
        for opt in [dict(paper_id="abc"), dict(limit=1), dict(rewrite=True),
                    dict(mode="search"), dict(method="hybrid")]:
            self.assertFalse(cache.resolve(Query(question="test", **opt), compute)[1])


class WebTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root / "indexes"
        folder.mkdir()
        doc = dict(title="Test paper", sections=[], blocks=[
            dict(type="text", page=4, bbox=[0,0,1,1], text="The model uses adaptive learning.")])
        paper = dict(paper_id="123", version="v1", year=2024, source_url=None)
        with closing(sqlite3.connect(folder/"section-aware.sqlite3")) as db, db:
            build(db, [(doc, paper)], Config())
        self.app = create_app(self.root)
        self.client = self.enterContext(TestClient(self.app))
        self.payload = dict(question="  adaptive  ", mode="search", method="keyword")

    def submit(self, **options):
        return self.client.post("/api/query", json={**self.payload, **options})

    def test_browser_and_local_search(self):
        self.assertIn("PaperMind", self.client.get("/").text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        self.assertEqual(self.client.get("/api/papers").json()[0]["passages"], 1)
        response = self.submit()
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertFalse(response.json()["cached"])
        self.assertEqual(response.json()["passages"][0]["page_start"], 4)
        self.assertTrue(self.submit(question="adaptive").json()["cached"])
        self.assertFalse(self.submit(paper_id="other").json()["passages"])
        self.assertEqual(self.client.get("/api/status").json()["cache"]["hits"], 1)

    def test_cited_qa_and_abstention(self):
        llm = self.app.state.workspace.llm = Mock()
        llm.generate.return_value = "adaptive learning"
        llm.count.return_value = 100
        result = self.submit(mode="ask").json()
        self.assertEqual(result["citations"][0]["quote"], "The model uses adaptive learning.")
        self.assertEqual(result["citations"][0]["chunk_id"], result["passages"][0]["chunk_id"])
        self.assertTrue(self.submit(mode="ask").json()["cached"])
        self.assertTrue(self.submit(mode="ask", question="missing").json()["abstained"])
        llm.generate.assert_called_once()

    def test_invalid_requests_unavailable_models_and_empty_library(self):
        for opt in [dict(question=" "), dict(question="word "*65), dict(limit=0),
                    dict(mode="invalid"), dict(unknown="bad")]:
            self.assertEqual(self.submit(**opt).status_code, 422)
        self.assertEqual(self.submit(method="hybrid").status_code, 503)
        with TestClient(create_app(self.root/"empty")) as client:
            self.assertFalse(client.get("/api/status").json()["ready"])
            self.assertEqual(client.post("/api/query", json=self.payload).status_code, 503)

    def test_restart_drops_cache(self):
        self.submit()
        with TestClient(create_app(self.root)) as client:
            self.assertFalse(client.post("/api/query", json=self.payload).json()["cached"])
