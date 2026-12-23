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
