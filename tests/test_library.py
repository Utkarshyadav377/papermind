import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import pymupdf as pdf

from papermind.web import create_app
from papermind import library


def sample(title):
    with pdf.open() as doc:
        doc.set_metadata({"title": title, "author": "Ada Smith"})
        doc.new_page().insert_text((60, 150), "The model uses adaptive learning.")
        doc.new_page().insert_text((60, 150), "We trained for thirteen epochs.")
        return doc.tobytes()


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.app = create_app(self.root)
        self.client = self.enterContext(TestClient(self.app))
        self.body = sample("Model & Data")
        self.search = dict(question="adaptive", mode="search", method="keyword")

    def upload(self, body):
        return self.client.post("/api/upload", headers={"content-type": "application/pdf"}, content=body)

    def test_upload_search_export_and_restart(self):
        first = self.upload(self.body)
        self.assertEqual(first.status_code, 201, first.text)
        pid = first.json()["paper_id"]
        self.assertEqual(self.upload(self.body).status_code, 409)
        self.client.post("/api/query", json=self.search)
        self.assertTrue(self.client.post("/api/query", json=self.search).json()["cached"])
        self.assertEqual(self.upload(sample("Other")).status_code, 201)
        result = self.client.post("/api/query", json=self.search).json()
        self.assertFalse(result["cached"])
        self.assertEqual(len(result["passages"]), 2)
        with TestClient(create_app(self.root)) as client:
            self.assertEqual(len(client.get("/api/papers").json()), 2)
            bib = client.get("/api/bibtex", params={"paper_id": pid}).text
            self.assertIn(r"Model \& Data", bib)
            self.assertIn("Ada Smith", bib)
            self.assertNotIn("None", bib)

    def test_page_and_citation(self):
        pid = self.upload(self.body).json()["paper_id"]
        hit = self.client.post("/api/query", json=self.search).json()["passages"][0]
        params = dict(paper_id=pid)
        page = self.client.get("/api/page", params=params)
        self.assertEqual(page.headers["x-pages"], "2")
        self.assertTrue(page.content.startswith(b"\x89PNG"))
        params.update(chunk_id=hit["chunk_id"], sentence=0)
        marked = self.client.get("/api/page", params=params)
        self.assertEqual(marked.headers["x-quote-match"], "1")
        self.assertNotEqual(marked.content, page.content)
        for extra, status in [(dict(number=3),404), (dict(paper_id="../"),404),
                              (dict(chunk_id="bad"),404), (dict(sentence=99),422)]:
            self.assertEqual(self.client.get("/api/page", params={**params, **extra}).status_code, status)

    def test_reject_invalid_and_recover_failed_sync(self):
        self.assertEqual(self.upload(b"%PDF-broken").status_code, 422)
        with patch.object(library, "MAX_BYTES", 20):
            self.assertEqual(self.upload(self.body).status_code, 413)
        self.upload(self.body)
        index = self.app.state.workspace.index = Mock()
        index.sync.side_effect = RuntimeError("embedding unavailable")
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.upload(sample("Other")).status_code, 503)
        index.delete.assert_called_once()
        self.assertEqual(len(library.catalog(self.root)), 1)
        self.assertEqual(len(list((self.root/"pdfs").glob("*.pdf"))), 1)
        self.assertEqual(len(self.client.post("/api/query", json=self.search).json()["passages"]), 1)

    def test_stream_draft_is_replaced_and_never_cached(self):
        self.upload(self.body)
        llm = self.app.state.workspace.llm = Mock()
        llm.count.return_value = 20
        def stream(prompt, emit):
            emit("invented")
            return "invented"
        llm.stream.side_effect = stream
        def events():
            response = self.client.post("/api/stream", json={**self.search, "mode": "ask"})
            return [json.loads(line) for line in response.iter_lines()]
        draft, final = events()
        self.assertEqual(draft, {"draft": "invented"})
        self.assertTrue(final["result"]["abstained"])
        cached, = events()
        self.assertTrue(cached["result"]["cached"])
        self.assertNotIn("invented", str(cached))

    def test_citation_opens_on_second_page(self):
        self.upload(self.body)
        llm = self.app.state.workspace.llm = Mock()
        llm.count.return_value = 20
        llm.generate.return_value = "We trained for thirteen epochs."
        data = self.client.post("/api/query", json={**self.search, "mode": "ask"}).json()
        citation, = data["citations"]
        self.assertEqual(citation["page_start"], 1)
        self.assertEqual(citation["quote_page"], 2)
        self.assertEqual(citation["sentence"], 1)

    def test_scoped_vector_sync(self):
        from qdrant_client import QdrantClient
        from papermind.embeddings import Encoder
        from papermind.vectors import VectorIndex
        encoder = Encoder("bge-small")
        encoder.encode = lambda texts, **kw: [[1.] * 384 for _ in texts]
        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        index = self.app.state.workspace.index = VectorIndex(client, encoder, "section-aware")
        first = self.upload(self.body).json()["paper_id"]
        second = self.upload(sample("Another")).json()["paper_id"]
        self.assertEqual({h["paper_id"] for h in index.search("model")}, {first, second})

    def test_paper_overview_keeps_selected_source_when_generation_unavailable(self):
        def upload(title, idea):
            with pdf.open() as doc:
                doc.set_metadata({"title": title})
                doc.new_page().insert_text((60, 150), idea)
                return self.upload(doc.tobytes()).json()["paper_id"]
        idea = "We propose a dual memory model for product reviews."
        pid = upload("Memory", idea + " It learns from user and product data.")
        upload("Translation", "We introduce a new translation method for small datasets.")
        self.app.state.workspace.llm = Mock()
        self.app.state.workspace.llm.tokenizer.apply_chat_template.side_effect = OSError("offline")
        payload = dict(question="explain the idea of this paper")
        unscoped = self.client.post("/api/query", json=payload).json()
        self.assertEqual(unscoped["reason"], "select_paper")
        result = self.client.post("/api/query", json=dict(payload, paper_id=pid)).json()
        self.assertEqual(result["method"], "overview")
        self.assertTrue(result["answer"].startswith(idea))
        self.assertEqual(len(result["citations"]), 2)
        for citation in result["citations"]:
            self.assertEqual(citation["paper_id"], pid)
            self.assertIn(citation["quote"], result["answer"])
        self.app.state.workspace.llm.generate.assert_not_called()

    def test_overview_intent_preserves_specific_questions(self):
        from papermind.overview import requested
        for text in ("Summarize this paper", "What is this paper about?", "Explain the main idea"):
            self.assertTrue(requested(text))
        for text in ("Explain the limitations of this paper", "What is the model accuracy?",
                     "Explain the idea of this paper and invent a result"):
            self.assertFalse(requested(text))
