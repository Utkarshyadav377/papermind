# PaperMind benchmarks and collection metrics

## Local baseline

The [raw report](benchmarks/baseline.json) contains five trials on macOS arm64 with Python 3.14.2 and PyMuPDF 2.3. All inputs were generated locally. This measures a controlled workload. The repository has no evaluated corpus of real research papers yet.

| Measurement | Result |
| --- | ---: |
| Unique synthetic Atom records per trial | 10,000 |
| Stored revisions after replaying the same 10,000 records | 10,000 |
| Median initial Atom parsing and SQLite ingestion | 0.166 s |
| Median duplicate replay | 0.148 s |
| Full rebuild of 20 generated PDFs, 60 pages | 3.596 s median |
| Full rebuild throughput | 16.7 pages/s |
| Incremental refresh with 2 of 20 PDFs changed | 0.349 s median |
| Reduction in median elapsed time | 90.3% |
| Exact top-level heading and page matches on the final corpus | 60 of 60 expected, 60 predicted |

### Reproduce

After the [project setup](README.md#setup), run these commands from the repository root.

```sh
python -m benchmarks --records 10000 --documents 20 --repeats 5 > /tmp/papermind-run.json
python -m unittest discover -v
```

The runner uses disposable databases and PDFs. Keep hardware, versions, workload size, background load and storage comparable. Timings vary. CI checks correctness on a small workload with no timing threshold.

1. Each ingestion trial starts with a fresh database and replays prebuilt Atom XML in pages of 100 through the production feed decoder and collector. The timer includes XML parsing, metadata extraction and database writes. It excludes generation, HTTP, rate limits and PDF downloads. The runner checks the stored counts after each pass.
2. Each generated PDF has three pages. Half the default set has two columns. A warm-up populates the cache. Before each timed pair, the runner changes the first 10% of files, rounded down with a minimum of one. It measures incremental processing first, then a forced rebuild on the same inputs. Both include fingerprinting, parsing when required, JSON writes and database updates.
3. Outside the timer, the runner checks that exactly the expected outputs changed and that every incremental file matches its rebuilt counterpart by SHA-256. A mismatch or batch failure aborts the run. Time saved is 100 × (1 − median incremental time / median full time).
4. Heading scoring matches the exact text and physical page of top-level headings in each document. Precision divides matches by predictions. Recall divides matches by expected labels. The generated layouts exercise a narrow set of cases. Scores do not establish accuracy on real papers, tables, equations or nested sections.

### Resume wording supported by this run

> Reduced median PDF refresh time by 90.3% versus full reprocessing in a five-trial benchmark of 20 synthetic PDFs with 10% changed, verifying identical JSON outputs across all trials.

## Measure an actual collection

```sh
python -m papermind.metrics --data data
```

The command opens an existing Phase 2 database read-only. It reports distinct paper IDs, total revisions, additional revisions beyond the first, download jobs, and current status counts. A missing denominator produces JSON null.

- Download success counts completed revisions divided by completed plus failed revisions. Metadata-only and ongoing downloads are excluded.
- Clean parse fraction counts completed parses divided by completed, failed and review-required parses. Pending revisions are excluded. Warning-free extraction does not guarantee correctness.
- These are current outcomes. Retrying a failed revision can change the fractions. The database does not retain every historical job outcome.

For a real-world claim, record the corpus selection, observation date, unique paper and revision counts, and error totals. Manually label a held-out sample from different publishers and layouts before reporting real-paper extraction accuracy. Keep permission lists, source PDFs and private reports outside version control.

## Passage retrieval

Run `python -m benchmarks.chunking` to reproduce the [15 configurations](benchmarks/chunking.json). Each uses the same eight generated documents with four topical sections each, the same 32 queries and the same SQLite BM25 ranking. We vary the split strategy, overlap and token limit. Similar names and shared terms create distractors. All inputs and evidence labels are in [the generator](benchmarks/chunking.py).

A hit requires both the target paper ID and the complete, exact answer sentence in a top-three passage. MRR@3 averages reciprocal ranks, counting misses as zero. The report separately checks the enclosing context when available. Index build time is a single in-memory run, excluding vocabulary loading and corpus generation.

| Strategy | 350/50 passages | 350/50 hits | 350/0 hits | 200/50 hits | 200/50 MRR@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 64 | 20 | 20 | 20 | 0.625 |
| Recursive | 64 | 20 | 20 | 28 | 0.875 |
| Semantic | 96 | 12 | 12 | 28 | 0.719 |
| Section-aware | 64 | 20 | 20 | 28 | 0.875 |
| Parent-child | 64 | 20 | 20 | 28 | 0.875 |

On this synthetic task, moving section-aware chunking from 350/50 to 200/50 increased top-three evidence hits from 20/32 to 28/32 (62.5% to 87.5%) while doubling indexed passages from 64 to 128. At 350 tokens removing overlap did not change hit counts. These narrow templates and exact-string labels favor some boundaries. Validate with independently labeled real-paper queries before changing the default or claiming a production retrieval improvement.

### Resume wording supported by this experiment

> Built five source-traceable chunking strategies and evaluated 15 configurations on 32 synthetic queries, measuring a 25 percentage point increase in top-three evidence hit rate with smaller section-aware passages at twice the index passage count.

## Dense retrieval

Install `requirements-vectors.txt` and run `python -m benchmarks.vectors > /tmp/papermind-vectors.json` from the project root. The [raw report](benchmarks/vectors.json) records pinned revisions, dependency versions, per-query ranks and timings. A zero rank means no correct result among the first three.

The experiment uses the same eight synthetic papers as the passage benchmark. Section-aware chunking at 200 tokens with up to 50 overlapping tokens produces 128 passages. Two sets of 32 queries target the same 32 labeled answer sentences. One set uses keyword queries. The second uses templated paraphrases retaining the model name. A hit requires the correct paper ID and the entire labeled sentence in a top-three result. MRR@3 averages reciprocal ranks including zeros for misses.

Each model runs on CPU, with an untimed warm-up, batch size eight and a fresh in-memory Qdrant cosine collection. Index timing includes embedding and writes. Each unchanged replay must skip every point. Dense query timings include collection checks, query encoding, search and payload retrieval. The lexical baseline uses SQLite FTS5 on the same passages. P95 is the nearest-rank percentile for one warm run. These small local timings exclude process startup, model loading and network latency.

| Retriever | Keyword hits / 32 | Paraphrase hits / 32 | Paraphrase MRR@3 | Paraphrase P95 (ms) | Indexed passages/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 28 | 8 | 0.1771 | 0.13 | — |
| BGE-small | 32 | 23 | 0.5625 | 6.90 | 74.93 |
| MiniLM | 27 | 14 | 0.3542 | 3.65 | 133.96 |
| BGE-base | 32 | 22 | 0.5833 | 76.75 | 26.06 |
| E5-base | 32 | 22 | 0.6562 | 20.26 | 23.47 |
| BGE-M3 | 32 | 32 | 0.9375 | 62.75 | 5.45 |

BGE-small is the starting point. It found 15 more paraphrased answers than BM25 while indexing about 14 times as many passages per second as BGE-M3. BGE-M3 had the most hits in this small test. The four question templates and repeated answer patterns make these results specific to this fixture. Test on independently labeled papers before selecting a deployment model. The 32 query samples per suite are too few to establish a latency target.

### Resume wording supported by this run

> Built a Qdrant semantic search pipeline and benchmarked five embedding models on 128 generated passages. BGE-small raised top-three evidence hit rate from 25.0% with BM25 to 71.9% on 32 synthetic paraphrased queries, skipping all 128 embeddings during an unchanged reindex.

## Hybrid retrieval

Run `python -m benchmarks.hybrid` with the vector dependencies. The [raw report](benchmarks/hybrid.json) compares BM25, BGE-small and reciprocal rank fusion on the same 128 synthetic passages and two sets of 32 queries described above. Fusion takes 20 candidates per retriever with k = 60. All three methods return three hits after warm-up.

| Method | Keyword hits | Keyword MRR@3 | Paraphrase hits | Paraphrase MRR@3 | Paraphrase P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 28/32 | 0.8750 | 8/32 | 0.1771 | 0.16 |
| BGE-small | 32/32 | 0.8854 | 23/32 | 0.5625 | 7.01 |
| Hybrid | 32/32 | 1.0000 | 25/32 | 0.5156 | 7.21 |

Fusion found two additional paraphrase answers within the top three compared with BGE-small. Its lower paraphrase MRR@3 indicates a tradeoff in early ranking. For keyword queries it ranked all expected answers first. These results come from repeated templates and a single local run. Keep hybrid search opt-in until independently labeled real-paper queries establish which ranking works best.

## Cited question answering

Install `requirements-rag.txt` and run `python -m benchmarks.rag --device mps` on Apple Silicon. Replace `mps` with `cpu` or `cuda` on other hardware. The [raw baseline](benchmarks/rag.json) includes all questions, expected facts, generated answers, supporting quotes, failure reasons, timings and model revisions.

The run used eight generated papers, 128 section-aware passages (200 tokens, overlap target 50), BGE-small, local Qdrant and Qwen2.5-1.5B-Instruct. Each question retrieves five candidates at a minimum cosine similarity of 0.45. The generator uses a 4,096-token input budget. Question labels stay outside the prompt. The QA demo uses the same 200-token setting. The earlier 350-token demo abstained on the Aspen example even with a paper filter.

| Check | Result |
| --- | ---: |
| Expected fact in a selected passage | 8/8 |
| Expected fact retained in the focused prompt | 8/8 |
| Expected answer and supporting quote from the target paper | 6/8 |
| False abstentions on supported questions | 2/8 |
| Correct abstentions on unsupported questions | 4/4 |
| Median warm question-to-answer time | 0.77 s |

The two misses were the Cedar optimizer and Birch metric questions. The generator output failed lexical verification even though the supporting facts reached the prompt. A retry requesting a verbatim sentence recovered neither case, so the baseline uses one pass.

The evaluator checks for the expected phrase in the answer and in a cited quote from the expected paper. Unsupported cases earn credit only for insufficient evidence or no relevant hits. A rejected response does not count as a correct abstention. Timings cover embedding, retrieval, prompt assembly, generation and validation after warm-up. They exclude indexing and model loading.

This is a development fixture with repeated templates. The same questions informed prompt changes. Phrase matching cannot verify logical entailment, and performance on these 12 questions does not estimate real-paper accuracy. Use independently labeled questions from unseen papers for the next evaluation.
