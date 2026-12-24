# PaperMind

PaperMind answers research questions with cited passages from permitted, versioned arXiv papers. Each content block points back to a page and bounding box in its source PDF.

See [Benchmarks and collection metrics](BENCHMARKS.md) for reproducible measurements and the local baseline.

The [real-paper benchmark](benchmarks/QASPER.md) evaluates retrieval and answer generation on 500 QASPER papers with separate development and test samples. [Results and limitations](BENCHMARKS.md#real-paper-evaluation) include false abstentions, citation checks and confidence intervals.

## Browser workspace

![PaperMind question composer and research suggestions](docs/workspace.png)

Ask questions with linked evidence, search passages directly, filter by paper and save passages for later. The **Ask** tab includes retrieval settings for keyword search, hybrid fusion and title-aware reranking with optional query rewriting. The frontend is served by FastAPI without a JavaScript build step.

### Run the ten-paper demo

From the repository root on macOS or Linux with Python 3.11+, run the following commands. The first setup downloads the checksum-pinned [QASPER](benchmarks/QASPER.md) archives and model weights. The demo uses ten papers from the evaluation corpus. Use other data for model tuning.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-web.txt
python -m benchmarks.web_demo
python -m papermind --data data/workspace embed --batch-size 16
PAPERMIND_DATA=data/workspace python -m uvicorn papermind.web:app --host 127.0.0.1 --port 8000
```

Visit [PaperMind](http://127.0.0.1:8000) or the [interactive API](http://127.0.0.1:8000/docs). Allow time for the first model-backed question. For an existing library, point `PAPERMIND_DATA` at its data directory (default `data`). The service reads the local section-aware SQLite snapshot and matching local BGE-small Qdrant collection. Leave `PAPERMIND_QDRANT_URL` unset when indexing for this demo. With only SQLite, use keyword search. Set `PAPERMIND_DEVICE` to `cpu`, `mps` or `cuda` to override automatic device choice.

### Working with your own papers

Start with an empty data directory for a personal library. Keep the evaluation demo separate so that adding papers does not change its results.

```sh
PAPERMIND_DATA=data/personal python -m uvicorn papermind.web:app --host 127.0.0.1 --port 8000
```

* In **Library → Upload PDF**, select an unlocked, text-based PDF you have permission to process. The limit is 25 MiB and 200 pages. Files with extraction warnings require review outside the UI. Only use trusted documents. Parsing runs locally in the web process.
* Uploaded PDFs and structured documents persist under the selected data directory. Identical uploads are rejected by content hash. Each import updates the section-aware keyword index, syncs an existing local BGE-small collection and clears cached answers. A new library starts with keyword retrieval. To enable hybrid retrieval, stop the service, run `python -m papermind --data data/personal embed` and restart.
* Use **New collection** and each paper’s **Collections** menu to organize reading lists. Uploads join the selected collection. Rename or delete a list without deleting its papers. Lists persist in this browser on this origin.
* Use **Read PDF** to navigate and zoom. **View citation in PDF** opens the supporting page and highlights the quote or, if text matching fails, the contributing passage blocks. Page images leave the original file unchanged. Text-only demo papers have no local PDF.
* Select **Ask this paper** and ask “Explain the idea of this paper” for a cited overview. PaperMind ranks proposal sentences, favors abstracts, introductions and conclusions, and selects up to three consecutive source sentences as evidence. This path uses the selected paper directly. If it finds no suitable passage, regular retrieval runs.
* **Ask** shows progress until verification finishes. Enable **Show unverified drafts** in retrieval settings to preview provisional text. The web app checks up to three generated sentences against the retrieved passages. If later text lacks support, a **Partial answer** label identifies the supported prefix. The default reranked mode gives additional weight to the authors’ own work within a selected paper. If the initial wording fails verification and the context belongs to one paper, the reranker and model can select a source sentence independently of the draft. This extra pass adds latency. A matching quotation establishes provenance but can still be incomplete or irrelevant. Only the final checked answer or abstention enters the cache. Cache hits and queries without evidence can finish without a draft.
* When the checked answer consists of direct quotations from one paper, PaperMind asks the local model to explain them in simpler language. **Explanation** separates that text from the original quotations and PDF links. Checks cover numbers, negation, word overlap, selected performance terms and a second review by the same model. These checks can miss errors. If a check fails, **From the paper** shows the original evidence. Generating and reviewing the explanation adds latency.
* **Compare papers** runs one question independently against two selected papers. Each column shows its own answer, evidence and citations. Choose a collection with two or more papers, or select **All papers**.
* **BibTeX** downloads one entry per paper. Verify the metadata before publishing. Local PDF authors may be incomplete and unknown fields such as publication year are omitted.

### API and caching

- `POST /api/upload?name=paper.pdf` accepts a raw `application/pdf` body. Returns indexed metadata on success.
- `GET /api/page?paper_id=…&number=1` renders a PNG with optional `chunk_id` and zero-based `sentence` for highlighting. Page numbers start at one.
- `GET /api/bibtex?paper_id=…` downloads a citation.
- `POST /api/stream` accepts the query payload below and emits newline-delimited JSON with optional `draft` fragments followed by a `result` or `error`.

- `GET /api/status` returns index availability, library counts and cache hits and misses.
- `GET /api/papers` lists paper metadata and passage counts.
- `POST /api/query` accepts `question`, `mode` (ask or search), `method` (keyword, hybrid or reranked), `limit` (1–10), optional `paper_id` and `rewrite`. Ask returns the verified answer or abstention, citations and selected context. Search skips generation. Both include `cached` and `elapsed_ms`.

```sh
curl http://127.0.0.1:8000/api/query -H 'Content-Type: application/json' \
  -d '{"question":"Why is launching a slot tagger for a new assistant domain expensive?","mode":"ask","method":"reranked"}'
```

Use **one worker on localhost**. This is a single-user application with no authentication. A shared library lock prevents concurrent CLI updates. Stop the service before changing the indexes from the CLI, sync both stores and restart. The app keeps a process-local LRU of 128 successful responses, including abstentions, with a ten-minute expiration. The key includes the question and all retrieval options. A restart clears the cache. Local inference is serialized to limit model memory and duplicate concurrent work. Requests that wait more than 30 seconds for the worker return HTTP 503. The last 30 questions with their paper selections and bookmarked excerpts persist in browser local storage on this origin. Clear history or remove bookmarks before sharing a browser.

See the [cache benchmark](BENCHMARKS.md#local-web-cache). For the optional browser test with Google Chrome installed, run `python -m pip install playwright` and `python -m benchmarks.browser_smoke` against the demo. Run `python -m benchmarks.library_smoke` for a separate Chrome test using two generated PDFs, a disposable library and the local answer model.

## Six-way RAG evaluation

[Compare six retrieval pipelines](BENCHMARKS.md#six-way-rag-evaluation) on 100 held-out questions spanning ten papers. The [200-question evaluation set](benchmarks/evalset/README.md) includes an offline review worksheet and a second, paper-disjoint development split. Independent human verification is pending.

Adding paper titles during reranking raised Recall@5 from 74.12% to 82.94% in this run. The title-aware pipeline answered only 11 of 85 answerable questions. Use `--rerank-titles` with `rerank-search` or `ask --reranker minilm` to try title scoring. Existing defaults are unchanged.

## Setup

Use Python 3.11+ on macOS or Linux and run from the project root. Ingestion alone uses the standard library. PDF parsing and its tests use PyMuPDF.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-api.txt httpx
python -m unittest discover -v
```

## Phase 5 · Ask a research question

PaperMind embeds a question with BGE-small, searches Qdrant for five passages and sends the qualifying excerpts to a local Qwen2.5-1.5B-Instruct model. The CLI prints one JSON object containing the answer, citations and retrieval details. Generation runs locally. A remote Qdrant instance receives the query vector and filters when configured.

### Try the demo

Install the dependencies in your active virtual environment. A first run downloads the pinned models, including approximately 3 GB for the generator. Allow additional RAM for inference. This demo uses the benchmark's 200-token passages. If you already have the QA demo index, skip its creation.

```sh
python -m pip install -r requirements-rag.txt
python -m benchmarks.chunking --demo-dir data/qa-demo --demo-size 200
python -m papermind --data data/qa-demo embed --batch-size 8
python -m papermind --data data/qa-demo ask "Which encoder was selected for Aspen?"
```

Try a question that the synthetic passages cannot answer.

```sh
python -m papermind --data data/qa-demo ask "What GPU model was used to train Willow?"
```

### Query your papers

After ingestion and parsing, build the passage snapshot and synchronize Qdrant. Repeat those two steps after corpus changes. Use an identical strategy, embedding model and namespace for indexing and questions.

```sh
python -m papermind chunk
python -m papermind embed
python -m papermind ask "How does the proposed approach reduce training cost?"
```

- Use `--paper-id`, `--version`, `--year` and `--section` to narrow retrieval before ranking. The optional `--model` selects the embedding model. The generator is pinned in `papermind/rag.py`.
- `--limit` sets the number of retrieved passages (default 5). The initial `--min-score 0.45` sets the minimum cosine similarity. Calibrate it for each corpus and embedding model.
- The initial `--context-tokens 4096` covers the complete chat prompt. The generator counts tokens with its own tokenizer and skips whole excerpts that do not fit. For longer passages, the prompt favors whole sentences sharing question terms plus the sentence following the best match. It can generate up to 160 additional tokens. The prompt uses the retrieved child text for parent-child indexes.
- Use `--device cpu`, `mps` or `cuda` to override automatic device selection for both models. Once weights are cached, set `HF_HUB_OFFLINE=1` for offline model loading.

### Read the result

Each citation includes the supporting quote, paper title, version, source URL when available, section path, chunk ID, cosine score and page locations. Bounding boxes and page ranges cover the cited passage. They may include more text than the quote. The application resolves citation metadata from Qdrant, matches a short answer to a supporting sentence in the prompt and rejects numbers missing from quoted support. It abstains if multiple papers match the same answer. This baseline handles single-sentence answers. Multi-paper synthesis requires a separate evaluation.

Check `abstained` before using the answer. Low scores, missing context, a model abstention, malformed output or unverifiable evidence yield an empty citation list and a reason. Missing models or indexes are operational errors. Valid source quotes do not guarantee that every claim follows from them. Review the evidence before relying on a conclusion.

Run `python -m benchmarks.rag` for the [end-to-end QA baseline](BENCHMARKS.md#cited-question-answering).

## Parse documents

Try a local PDF without setting a contact or opening the ingestion database.

```sh
python -m papermind parse --pdf /path/to/paper.pdf > document.json
```

For the managed collection, use the same data directory as ingestion. The first command parses every successfully downloaded revision. The second exports the manifest.

```sh
python -m papermind parse
python -m papermind export --history > manifest.jsonl
```

Add `--parse` to `sync` or `download` to run parsing after downloads, including on each scheduled run. This checks all previously downloaded revisions in the database. The permission file controls downloads only. Unchanged successful outputs are skipped based on PDF SHA-256, title, schema version and output existence. Use `parse --force` to rebuild. A failed document returns a nonzero batch exit code after the rest have been attempted.

Use the manifest's `document_path` under the data directory to select outputs. An older file can remain on disk after a failed reparse. The manifest clears that path on failure. Download and parsing statuses are separate.

| parse_status | Meaning |
| --- | --- |
| null | No parsing result yet |
| completed | JSON saved without detected extraction issues |
| needs_review | JSON saved with warnings such as unreadable pages |
| failed | No usable output for this run. See parse_error and retry with parse |

### Document format

* Batch outputs in `data/documents/` carry source ID, version, URL, PDF path and SHA-256. Standalone output records the local PDF path.
* `title` uses ingestion metadata when available. `title_locations` contains any detected title lines. `pages` lists physical pages and dimensions. A page number is one-based. Bounding boxes use [left, top, right, bottom] in points from the top left of the unrotated page.
* Read root `blocks` first, then traverse `sections` in order. Each section has a heading, level, location, blocks and child sections. Numbered subsections nest by depth. The abstract is a section when detected. References live separately in `references`, with an optional `references_heading`.
* Each block has type, text, page and bbox. Table blocks include rows. Figure and table captions remain in reading order. Equations and multi-span text retain font and position data where available.

### Extraction limits

The parser uses embedded text, repeated margin detection, typography and a two-column layout heuristic. Unequal columns, unruled tables, inline headings and custom math fonts can require review. Equations preserve available glyphs without reconstructing LaTeX. Scans require external OCR. Inspect `warnings` and spot-check source coordinates before indexing. Run untrusted PDF processing in an isolated worker with resource limits.

## Collect papers

Set a real operator contact in your environment. Replace the example address below.

```sh
export PAPERMIND_CONTACT='operator@example.org'
python3 -m papermind sync --category cs.CL --topic "language models" --initial 100
python3 -m papermind export > papers.jsonl
python3 -m papermind export --history > versions.jsonl
```

Use either filter alone or combine them with AND. A topic is a quoted phrase across all searchable fields. Category matches include cross-listings. The exported category is the primary category. Each JSON line includes the requested fields plus abstract, categories, UTC timestamps, relative PDF path, download attempts and last error. Year comes from the original publication date.

## Approved PDFs

By default the worker only saves metadata. After verifying permission for your intended use, create permissions.txt with one **exact versioned ID** per line. For example, if approved, enter `2106.09685v2`. Blank lines and comments starting with # are allowed. Keep your permission evidence separately. Each revision needs its own approval.

```sh
python3 -m papermind download --permissions permissions.txt
```

This processes matching versions already in the database across all searches. Unknown IDs wait for discovery. Removing an entry prevents future downloads and leaves existing files untouched. The worker streams up to 64 MiB per PDF, checks header, length when supplied and EOF, then renames the temporary file into data/pdfs. Treat PDFs as untrusted input. These checks do not validate the full document.

## Scheduled updates

```sh
python3 -m papermind sync --category cs.CL --topic "language models" --permissions permissions.txt --interval 86400
```

Omit the permissions option for metadata only. The foreground worker runs immediately, then waits the specified seconds after each run. Use a process supervisor for reboot recovery, or schedule a one-shot sync without --interval using cron. Set the working directory and contact in the service environment. One-shot commands return nonzero on failure. Monitor stderr for errors in continuous mode.

* The first run saves up to the newest 100 results by default. Subsequent runs page backwards by update time through a 24-hour overlap with the previous high-water mark. They can exceed the initial count. Use --full for a reconciliation scan of a narrow query, including older results. Scans exceeding 30,000 results fail without advancing the checkpoint.
* Each search has its own checkpoint in data/papers.sqlite3. Pages commit independently. A failed search leaves the prior checkpoint intact. arXiv results can shift during pagination or appear late. Periodically reconcile narrow searches. Only versions observed while matching a search are retained. The API does not return every historical revision in a search.
* The global key is arXiv ID plus numeric version. Repeated observations refresh metadata and preserve download status. Export selects the highest observed revision per ID unless --history is used. Distinct IDs with similar content remain separate.
* Status progresses from metadata_only to downloading and then completed or failed. Attempts count download jobs. Each job has up to four HTTP attempts for transient failures with exponential backoff, jitter and Retry-After handling. Rerun with the same permissions to recover failed or interrupted jobs and missing files. A metadata-only run leaves previous download states intact.
* Use the same data directory for all searches (override with --data before the command). A file lock rejects concurrent writers. Request starts are spaced at least 3.1 seconds apart across runs sharing the database. Separate deployments need shared rate coordination. Back up SQLite with its online backup API and retain the PDFs and approval file.

Review [arXiv API terms](https://info.arxiv.org/help/api/tou.html), [bulk access guidance](https://info.arxiv.org/help/bulk_data.html) and [licenses](https://info.arxiv.org/help/license/index.html). Link readers to the source URL. This worker targets focused searches. Use the dedicated bulk services for corpus-scale harvesting.

## Build and search passages

Install the current requirements first. Chunking uses tiktoken and downloads the selected vocabulary into its cache on first use. Search uses SQLite with FTS5 and needs no embedding service.

```sh
python -m papermind chunk
python -m papermind search "low rank adaptation" --limit 5
python -m papermind passages > data/passages.jsonl
```

Run `chunk` after parsing or updating the collection. It reads the latest observed revision of each paper, includes only completed downloads with clean parses, and excludes references. A paper with an unparsed newer revision is skipped. Each successful build replaces the selected strategy's entire snapshot in `data/indexes/`. Other strategies are independent. A failed or empty build leaves the old snapshot searchable. Rebuild before relying on results after changes to the corpus.

To try one Phase 2 JSON file, use a separate directory. Supplying `--document` replaces that strategy's snapshot with only this document.

```sh
python -m papermind --data data/example chunk --document document.json --paper-id example --year 2024
python -m papermind --data data/example search "encoder"
```

For a generated demo with all five strategies, choose a new directory.

```sh
python -m benchmarks.chunking --demo-dir data/demo
python -m papermind --data data/demo search "Cedar optimizer gradient" --strategy parent-child --limit 1
```

### Strategy and token budget

Use the same `--strategy` for chunking, search and export. Each strategy resets at every section, including nested subsections. Front matter is indexed separately. The defaults are `--strategy section-aware --size 350 --overlap 50 --encoding cl100k_base --model-limit 8192`. Set the encoding and input ceiling for the embedding model you choose. Reserve space in the ceiling for any prefix or extra metadata you add downstream. The enforced token limit covers passage text only.

| Strategy | Boundary rule |
| --- | --- |
| fixed | Slide a token window with Unicode-safe boundaries. |
| recursive | Try paragraph breaks, sentence endings, whitespace, then hard token cuts. |
| semantic | Prefer topic changes using local TF-IDF sentence vectors and truncated SVD for longer batches. Adjacent cosine similarity below 0.20 marks a candidate break. |
| section-aware | Prefer intact source blocks, including short blocks, before splitting oversized content. |
| parent-child | Search smaller recursive windows and return their enclosing section-local context of up to three times the size setting. |

Overlap is a target. Natural boundaries, short spans and Unicode can reduce it. There is no overlap across sections or parent boundaries. Parent contexts can exceed the embedding limit. They are omitted from search ranking and default JSONL export. Use `passages --strategy parent-child --include-parents` to export both roles.

Search uses BM25 on text, section headings and title, matching any query term. The semantic strategy changes where passages split. Retrieval remains lexical. Each hit carries a deterministic ID, paper ID, version, year, title, source URL, heading path, page range, text and token count. Each location names a source block, page, bounding box and half-open character range within that block. Section indices count nonempty sections in traversal order starting at zero. Standalone JSON may lack a year or URL. Supply `--year` for local files when known.

See the [strategy comparison](BENCHMARKS.md#passage-retrieval) before choosing a configuration.

## Semantic search with Qdrant

Install the inference dependencies in the same environment. The first embedding run downloads the selected model from Hugging Face. The CLI uses BGE-small and the section-aware snapshot by default.

```sh
python -m pip install -r requirements-vectors.txt
python -m papermind chunk
python -m papermind embed --batch-size 16
python -m papermind semantic-search "How are adapter weights trained?" --limit 5
```

To try this on the generated demo, first generate the Phase 3 demo directory above if it doesn't already exist.

```sh
python -m papermind --data data/demo embed --batch-size 8
python -m papermind --data data/demo semantic-search "How were Cedar's parameters updated?" --year 2024 --section Training --limit 1
```

Search returns JSON lines ranked by descending cosine similarity. Each result includes the passage, model repository and revision, original source locations and, for child hits, parent context. Combine exact filters with `--paper-id`, `--version v2`, `--year 2021` and `--section "2 Methodology"`. Section matching includes ancestors and requires the full heading as stored. Parent text is context only. BM25 remains available through `search`.

### Encoders

| CLI model | Hugging Face repository | Dimensions | Input convention |
| --- | --- | ---: | --- |
| bge-small | BAAI/bge-small-en-v1.5 | 384 | Retrieval instruction on queries |
| minilm | sentence-transformers/all-MiniLM-L6-v2 | 384 | Plain text |
| bge-base | BAAI/bge-base-en-v1.5 | 768 | Retrieval instruction on queries |
| e5-base | intfloat/e5-base-v2 | 768 | Separate query and passage prefixes |
| bge-m3 | BAAI/bge-m3 | 1024 | Dense vector only |

[The registry](papermind/embeddings.py) pins immutable revisions. Each collection name includes namespace, strategy, model alias, revision and vector format version. A new revision starts a new collection. Use identical `--model`, `--strategy` and `--namespace` values across commands. Select `--device cpu`, `mps` or `cuda` as available. After caching the model, set `HF_HUB_OFFLINE=1` to avoid Hub checks.

The tokenizer used in Phase 3 can split text differently from each model. Input validation includes special tokens and instructions. Oversized batches fail with the measured length instead of silently dropping text. For MiniLM's 256-token limit, start with `chunk --size 200 --overlap 50` and reduce the size further if needed. Rebuilding the same chunk strategy replaces its SQLite snapshot for all future indexing runs.

### Update or remove a document

```sh
python -m papermind embed --paper-id 2106.09685 --force
python -m papermind vector-delete --paper-id 2106.09685
```

- After a corpus change, rebuild the Phase 3 snapshot and rerun `embed`. The selected snapshot is authoritative. The worker scans existing point IDs, embeds missing passages in batches and removes obsolete IDs only after successful uploads. An unchanged replay performs no inference. An empty snapshot aborts without pruning.
- Use `--paper-id` to scope reconciliation to one paper. Use `--force` to re-encode even unchanged passages. A failed run may leave both new and old points visible. Rerun the same command to finish reconciliation.
- `vector-delete` removes all vectors for the given ID from the selected collection only. PDFs, parsed JSON, lexical snapshots and other model collections remain. A subsequent sync will restore the paper if it is still in the source snapshot. For a lasting removal, exclude the source from the corpus and rebuild affected snapshots and collections.
- Bulk indexing reads the complete snapshot and scans the selected collection's IDs for each run. Only changed passages incur embedding and upload costs.

### Storage and deployment

By default Qdrant runs embedded with persistent storage under `data/qdrant/`. The CLI shares the project's local writer lock. For a server, set `PAPERMIND_QDRANT_URL`, provide `PAPERMIND_QDRANT_API_KEY` via the environment when required and specify a unique `PAPERMIND_NAMESPACE` for each corpus. Use HTTPS for remote connections. Server mode sends vectors and source passage payloads to that endpoint and creates filter indexes. Keep demos separate from live corpora and run one writer per collection across hosts.

Run `python -m benchmarks.vectors` for the five-model experiment, or select a subset with `--models bge-small minilm`. See [retrieval results](BENCHMARKS.md#dense-retrieval).

## Hybrid retrieval

After running `chunk` and `embed` for the same strategy, combine exact terms with semantic matches.

```sh
python -m papermind hybrid-search "What is the role of the output projection matrix W_O in LoRA?"
python -m papermind hybrid-search "low rank adaptation" --candidates 30 --rrf-k 60 --limit 5
python -m papermind --data data/demo hybrid-search "How were Cedar's parameters updated?" --section Training --year 2024 --limit 1
```

The command takes the same model, strategy, namespace, device and metadata filters as semantic search. Both retrievers filter before selecting candidates. By default, SQLite BM25 and Qdrant cosine search each contribute up to 30 candidates. Fusion returns up to 20 distinct passages. Set `--candidates` between your result limit and 100.

SQLite treats underscore-separated identifiers such as `W_O` as adjacent tokens. This avoids matches on `W` alone but also matches `W O`. Other query terms such as `LoRA` can match independently.

Reciprocal rank fusion adds `1 / (k + rank)` for each list containing a passage, using one-based ranks and `--rrf-k 60` by default. The output contains one record per chunk ID. The fused score reflects rank agreement. The `retrieval` object exposes each contributing rank and raw score. Ties sort by chunk ID.

The SQLite snapshot determines which chunks are eligible. Hybrid retrieval drops vector hits absent from that snapshot. A vector-only deletion still leaves the paper eligible through BM25. Refresh both stores after corpus changes and use matching namespaces. See the [hybrid comparison](BENCHMARKS.md#hybrid-retrieval).

## Phase 7 · Rerank evidence before generation

Use the same SQLite snapshot and Qdrant collection as hybrid search. The following commands use the Phase 5 demo and the dependencies in `requirements-rag.txt`. The first run downloads the selected reranker. Existing indexes need no changes.

```sh
python -m papermind --data data/qa-demo rerank-search "Which encoder was selected for Aspen?"
python -m papermind --data data/qa-demo ask "Which encoder was selected for Aspen?" --reranker minilm --context-tokens 4096
```

The cross-encoder scores the question and each of up to 20 fused passages together. It processes eight pairs at a time, reserves space for the full question and truncates passage tails at 512 combined tokens for scoring. Generation receives whole excerpts. Repeated text with different whitespace is scored once, keeping the first fused source. Ties preserve hybrid order.

- `rerank-search` defaults to `minilm`. Use `--reranker bge-base` or `--reranker bge-m3` for the larger models. The dense embedding model is still selected with `--model`. Plain `ask` keeps the Phase 5 dense baseline.
- The new `score` is a raw relevance logit. Higher values rank first within a model. `hybrid_rank`, `hybrid_score` and the original retrieval details remain available in search results. Use `--min-logit` for a manual cutoff or `--calibration benchmarks/rerank_results.json` to load the matching model revision’s development cutoff. Filtering is off by default. See the [calibration results](BENCHMARKS.md#cross-encoder-reranking) before choosing one. The cosine flag `--min-score` applies only to dense QA.
- `--limit 5` sets the final passage count (1–20). By default, the first pass takes up to two passages per paper. Remaining slots are filled in score order. Adjust with `--per-paper` or set it to the limit to preserve score order.
- For a parent-child index, pass `--strategy parent-child --expand-parents`. Selection scores the child, includes its parent only once and records the matched `child_id` alongside the parent's source locations. If the parent exceeds the QA budget, selection tries the child.
- Reranked QA counts the complete prompt using the Qwen tokenizer. It skips oversized passages and tries lower-ranked ones until the limit or candidate pool is exhausted. If none fit or pass the cutoff, QA abstains without generation. `prompt_tokens` excludes up to 160 additional generated tokens.

## Phase 8 · Query rewriting

Preview how PaperMind will search before running retrieval. The default preview uses local English rules with no index or model dependency.

```sh
python -m papermind rewrite-query "hey could you please tell me how LoRA reduces params thanks!"
python -m papermind rewrite-query "how LoRA reduce params" --rewrite-llm
```

The first preview returns `how LoRA reduces parameters`. Add one of the following flags to `search`, `semantic-search`, `hybrid-search`, `rerank-search` or `ask`. Without a flag, the existing pipeline uses the original query.

- `--rewrite` removes common conversational wrappers, expands selected lowercase shorthand and repairs a small vocabulary of typing mistakes. Quoted phrases, inline code, math spans and compound identifiers such as `W_O` are protected in common formats.
- `--rewrite-llm` applies the rules and then requests a grammar edit from the local Phase 5 Qwen model. Install `requirements-rag.txt` first. The model may be downloaded on first use. The editor skips long questions and sensitive syntax such as inline math. It falls back to the rules query when the output changes the ordered content tokens, drops a negation or adds numbers. These checks cannot guarantee equivalent meaning.

```sh
python -m papermind --data data/qa-demo ask "pls which encoder was selected for Aspen thanks" --rewrite --reranker minilm
```

The retrieval and reranking stages use the edited query. The generator still receives the original question. Results include a `rewrite` record with the original and effective queries, requested mode and change status. Metadata filters and citation checks are unchanged. Review ambiguous abbreviations with the preview command. The [stress test](BENCHMARKS.md#query-rewriting) measures the rules option separately.
