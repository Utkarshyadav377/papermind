# PaperMind benchmarks and collection metrics

## Six-way RAG evaluation

**Which change improved evidence retrieval?** Adding paper titles to MiniLM scoring increased Recall@5 from 74.12% to 82.94%. The final variant found at least one reference paragraph for 77 of 85 answerable questions. **Which configuration returned the most correct answers?** Hybrid without reranking, with 8 of 85. The title-aware variant returned 5 correct answers. Improving evidence selection alone did not fix the answer verifier.

We ran 600 warm local requests on Apple Silicon, six configurations on each of the same 100 held-out questions. Each searched 600 chunks from ten papers without a paper-ID hint. The [custom dataset](benchmarks/evalset/README.md) has 100 additional development questions on ten different papers. These are original AI-authored annotations awaiting human verification. The [published observations](benchmarks/evalset/observations.jsonl) and [full report](benchmarks/evalset/results.json) include the individual rankings, category breakdowns and model revisions.

| Experiment | Recall@5 | MRR@5 | Faithfulness | Estimated P95 | External API cost/query |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 only | 72.35% | 0.596 | 92.9% (13/14) | 2.52 s | $0 |
| Vector search only | 61.18% | 0.481 | 87.1% (27/31) | 2.47 s | $0 |
| Hybrid search | 73.53% | 0.566 | 95.0% (19/20) | 2.76 s | $0 |
| Hybrid + reranking | 74.12% | 0.712 | 95.7% (22/23) | 2.79 s | $0 |
| Hybrid + reranking + rewriting | 74.12% | 0.712 | 95.7% (22/23) | 2.63 s | $0 |
| Final pipeline with title-aware reranking | 82.94% | 0.806 | 100% (19/19) | 2.58 s | $0 |

Faithfulness counts supported claims among returned answers. A single AI reviewer assessed all 38 distinct answer and citation combinations. The final pipeline produced just 13 answers, including two responses to ambiguous questions. Its 19 supported claims provide limited evidence about general reliability. Local API cost excludes hardware and electricity. Retrieval and generation ran in separate processes after memory pressure in two discarded pilots. Timings add the measured stages for each request. The single run cannot establish small speed differences.

### Retrieval and answer quality

| Method | Precision@5 | nDCG@5 | Hit@5 | Correct / 85 | Relevant / returned | Valid citations | Abstention accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 16.94% | 0.599 | 80.00% | 3 | 5/9 | 8/9 | 22% |
| Vector | 14.35% | 0.492 | 69.41% | 6 | 12/19 | 17/19 | 30% |
| Hybrid | 17.18% | 0.586 | 80.00% | 8 | 10/14 | 13/14 | 25% |
| Reranked | 17.41% | 0.697 | 81.18% | 5 | 8/16 | 15/16 | 27% |
| Rewritten | 17.41% | 0.697 | 81.18% | 5 | 8/16 | 15/16 | 27% |
| Title-aware | 19.76% | 0.782 | 90.59% | 5 | 7/13 | 13/13 | 24% |

The final pipeline withheld 74 of 85 answerable cases and 13 of 15 negative cases. Ten negative cases elicited an explicit UNKNOWN. Three were withheld by validation. The title-aware run achieved 100% retrieval recall on the ten arithmetic questions but answered none correctly. No comparison question received an answer. The generator requests a single sentence supported by a single quote, which limits multi-source synthesis and calculation. Only one test query changed under the rewrite rules. See the [noisy-query experiment](#query-rewriting) for a separate stress test.

Claim-level citation completeness equaled faithfulness in this audit, since all supported claims also had a supporting citation. Unsupported claim rates in table order were 7.1%, 12.9%, 5.0%, 4.3%, 4.3% and 0%. Treat these as descriptive results on a small sample. Questions share papers, the references are not exhaustive, and many negative controls ask for obviously absent details.

### System measurements

| Method | Mean | P50 | P99 | Median TTFT | Tokens/query | Estimated serial RPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1.70 s | 1.67 s | 3.98 s | 811 ms | 789 | 0.587 |
| Vector | 1.70 s | 1.70 s | 3.07 s | 804 ms | 802 | 0.590 |
| Hybrid | 1.77 s | 1.67 s | 4.37 s | 824 ms | 803 | 0.565 |
| Reranked | 1.82 s | 1.75 s | 3.30 s | 894 ms | 821 | 0.551 |
| Rewritten | 1.80 s | 1.75 s | 3.30 s | 896 ms | 821 | 0.555 |
| Title-aware | 1.85 s | 1.80 s | 3.47 s | 907 ms | 822 | 0.541 |

No request errors occurred in the completed run. The response cache was disabled, yielding zero hits. TTFT measures the first internal token before verification. Building the SQLite snapshot from parsed text took 0.157 s. Encoding and indexing 600 chunks took 6.88 s (87.17 chunks/s). The separate [ingestion benchmark](#local-baseline) measured approximately 60,137 synthetic Atom records/s excluding network and downloads. See [reproduction instructions and metric definitions](benchmarks/evalset/README.md).

## Real-paper evaluation

The [QASPER protocol](benchmarks/QASPER.md) uses 500 question–paper pairs across 500 real NLP papers and 24,140 section-aware passages. We evaluated a single question per paper from [Dasigi et al.](https://aclanthology.org/2021.naacl-main.365/), with the paper known at query time. There are 200 development papers and 300 separate test papers. All 300 test questions have at least two annotations. Answerability must agree, but the annotators can give different reference answers.

### Held-out QA results

BGE-small retrieved ten candidates per question. The frozen Phase 5 prompt used up to the first five. Local Qwen2.5-1.5B-Instruct ran on Apple Silicon with MPS. Latency below adds paired retrieval and generation measurements from separate runs.

| Outcome | Held-out value | 95% interval |
| --- | ---: | ---: |
| False abstentions on answerable questions | 205/245 (83.7%) | 78.5–87.8% |
| Mean token F1 including abstentions | 0.0477 | 0.0299–0.0698 |
| Exact answer matches | 2/245 (0.8%) | 0.2–2.9% |
| Quote found in annotated evidence among answered positive cases | 19/40 (47.5%) | 32.9–62.5% |
| Explicit evidence abstentions on unanswerable questions | 14/55 (25.5%) | 15.8–38.3% |
| Returned an answer on an unanswerable question | 10/55 (18.2%) | 10.2–30.3% |
| Estimated warm median / P95 | 1.54 s / 2.87 s | — |

**The main failure was verification.** The first five chunks touched annotated evidence on 198 of 245 answerable questions. Of these 198, the validator rejected 162 outputs, the generator reported insufficient evidence twice and the pipeline returned 34 answers. A hit may include a different part of the paragraph or lose evidence during prompt selection. This breakdown cannot tell us how many rejected answers were actually correct. On 55 unanswerable questions the pipeline withheld 45 answers, including 31 rejected outputs. Reporting 45 correct abstentions would overstate evidence recognition.

A separate [assistant review](benchmarks/qasper_labels.json) of all 50 returned test answers classified 12 as correct, 10 as partial, 26 as misses and two as unsupported. The frequent misses show how a quote can support an answer that fails to address the question. These exploratory labels come from one AI reviewer. Independent human review is still needed to estimate hallucination rates.

### Held-out retrieval

The 245 answerable test questions contribute to retrieval metrics. The other 55 have no positive evidence target. The paired bootstrap compares identical question–paper pairs.

| Retriever | Recall@5 | Recall@10 | Precision@5 | MRR@10 | nDCG@10 | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 46.36% | 64.56% | 19.67% | 0.441 | 0.382 | 0.56 ms |
| MiniLM | 55.20% | 70.76% | 25.55% | 0.561 | 0.474 | 9.45 ms |
| BGE-small | 60.80% | 73.38% | 27.67% | 0.604 | 0.499 | 16.85 ms |
| BGE-base | 58.23% | 74.75% | 26.37% | 0.593 | 0.490 | 25.74 ms |
| E5-base | 63.19% | 75.78% | 27.76% | 0.604 | 0.501 | 28.70 ms |
| BGE-M3 | 66.64% | 77.64% | 30.53% | 0.658 | 0.533 | 48.54 ms |

BGE-M3 had the highest observed evidence recall, 20.3 percentage points above BM25 at rank five (paired 95% interval 15.1–25.4 points). BGE-small gained 14.4 points (9.0–19.9) with lower P95 search latency than BGE-M3. BGE-M3 used half precision and smaller batches on MPS. P95 includes all 300 test queries. See the [aggregate results](benchmarks/qasper_results.json) for both splits, model versions, denominators and uncertainty. Comparisons are exploratory and intervals are unadjusted for multiple comparisons.

### Resume wording supported by the real-paper run

> Benchmarked five embedding models and BM25 on 24,140 passages from 500 NLP papers. BGE-M3 raised within-paper evidence Recall@5 from 46.4% to 66.6% across 245 answerable held-out queries.

## Local baseline

The [raw report](benchmarks/baseline.json) contains five trials on macOS arm64 with Python 3.14.2 and PyMuPDF 2.3. All inputs were generated locally. This measures a controlled workload. The real-paper evaluation above measures the QA pipeline separately.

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

### Phase 6 on real papers

Run `python -m benchmarks.qasper download` and then `python -m benchmarks.qasper_hybrid --device mps --output benchmarks/qasper_hybrid_results.json` with the vector dependencies installed. Use CPU or CUDA as appropriate. The [report](benchmarks/qasper_hybrid_results.json) uses the same [QASPER splits](benchmarks/QASPER.md) and BGE-small revision as Phase 5. Top-30 checkpoints live separately from the original top-10 rankings. Use `--report-only` to recompute results from both cached rankings.

Each query searches its known paper. We retrieved up to 30 passages per method across 500 papers (24,140 passages). We fused the two lists by chunk ID with reciprocal rank fusion (k = 60) and retained up to 20. The following results cover the 245 answerable questions among 300 held-out papers. Recall measures the mean fraction of annotated evidence paragraphs touched by the returned chunks, counting each paragraph once per question.

| Ranking | Recall@5 | Recall@10 | Recall@20 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 46.36% | 64.56% | 83.34% | 0.441 |
| BGE-small | 60.80% | 73.38% | 87.15% | 0.604 |
| Hybrid | 59.72% | 75.62% | 88.62% | 0.577 |

Hybrid Recall@20 gained 5.28 percentage points over BM25 (paired bootstrap 95% interval +2.62 to +8.31) and 1.47 points over BGE-small (−1.17 to +4.10). The latter interval includes zero. At five passages, fusion trailed BGE-small by 1.07 points (−5.16 to +3.13). Keep hybrid search opt-in for candidate generation. The five-passage QA default remains BGE-small. This experiment measures within-paper retrieval only. It does not measure answer quality or live latency.

### Earlier synthetic comparison

Run `python -m benchmarks.hybrid` with the vector dependencies. The [raw report](benchmarks/hybrid.json) compares BM25, BGE-small and reciprocal rank fusion on the same 128 synthetic passages and two sets of 32 queries described above. Fusion takes 20 candidates per retriever with k = 60. All three methods return three hits after warm-up.

| Method | Keyword hits | Keyword MRR@3 | Paraphrase hits | Paraphrase MRR@3 | Paraphrase P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 28/32 | 0.8750 | 8/32 | 0.1771 | 0.16 |
| BGE-small | 32/32 | 0.8854 | 23/32 | 0.5625 | 7.01 |
| Hybrid | 32/32 | 1.0000 | 25/32 | 0.5156 | 7.21 |

Fusion found two additional paraphrase answers within the top three compared with BGE-small. Its lower paraphrase MRR@3 indicates a tradeoff in early ranking. For keyword queries it ranked all expected answers first. These results come from repeated templates and a single local run. The real-paper comparison above uses the current defaults.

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

## Cross-encoder reranking

The [Phase 7 protocol](benchmarks/QASPER.md#cross-encoder-comparison) reuses the Phase 6 top 20 hybrid candidates from each known paper. Three pinned cross-encoders each scored 500 questions across the development and test splits. See the [aggregate report](benchmarks/rerank_results.json) for model revisions, development thresholds and confidence intervals.

### Held-out evidence ranking

The 245 answerable test cases contribute to quality metrics. Hit@5 counts questions with any annotated paragraph in the first five passages. Recall@5 averages the fraction of annotated paragraphs covered per question. Times cover the reranking step on all 300 test queries using Apple MPS, FP16 and batches of up to eight pairs.

| Ranking without cutoff | Recall@5 | Hit@5 | Precision@5 | MRR@5 | Median | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 59.72% | 79.18% | 27.02% | 0.560 | — | — |
| MS MARCO MiniLM-L-6-v2 | 68.34% | 87.35% | 30.78% | 0.672 | 50.66 ms | 69.61 ms |
| BGE reranker base | 56.28% | 77.55% | 25.14% | 0.520 | 287.50 ms | 366.21 ms |
| BGE reranker v2 M3 | 68.11% | 87.35% | 30.04% | 0.671 | 971.74 ms | 1145.57 ms |

MiniLM gained 8.62 percentage points of Recall@5 over hybrid (paired bootstrap 95% interval +4.79 to +12.82). BGE-M3 gained 8.39 points (+3.93 to +12.84). BGE-base lost 3.45 points (−8.17 to +1.33). Intervals are exploratory and unadjusted for multiple comparisons. MiniLM and BGE-M3 each retrieved some evidence on 214 of 245 questions, compared with 194 for hybrid. MiniLM is the default reranker because it offered similar observed coverage at much lower latency. Dense QA is still available as the default for plain `ask`.

### Threshold tradeoff

Each cutoff retained at least 95% of unfiltered macro Recall@5 on the 155 answerable development cases. These cutoffs reduce held-out recall and leave passages for most unanswerable questions. Filtering is optional. Check thresholds again for different domains, retrieval pools or model precision.

| Reranker | Development logit cutoff | Test Recall@5 after filtering | Empty results on unanswerable test cases |
| --- | ---: | ---: | ---: |
| MiniLM | −8.1328125 | 63.84% | 9/55 |
| BGE-base | −8.1171875 | 52.06% | 3/55 |
| BGE-M3 | −5.921875 | 65.75% | 10/55 |

The evaluation covers within-paper evidence selection before prompt packing. Cross-paper retrieval and final answer accuracy require separate measurements.

### Resume wording

> Benchmarked three cross-encoders on 500 QASPER papers and improved within-paper evidence Recall@5 from 59.72% to 68.34% over hybrid retrieval on 245 answerable held-out questions, with 51 ms median reranking latency on Apple Silicon.

## Query rewriting

Phase 8 tests the optional `--rewrite` rules on 400 answerable QASPER questions, one per paper, spanning 19,721 passages. We used 155 development and 245 held-out questions. Each original question ID seeds a deterministic choice of a conversational wrapper, a swap of two different interior letters in a lowercase word, or both. Questions without an eligible word receive a wrapper. This is synthetic noise on human questions. The editing rules and noise generator share some phrases and typo patterns, so results may differ on natural user queries.

On each known paper, the original, perturbed and rewritten queries use the same SQLite and Qdrant indexes, BGE-small, top-20 hybrid fusion and MiniLM reranking. Each metric counts unique annotated evidence paragraphs in the first five results. The [aggregate report](benchmarks/query_rewrite_results.json) includes unchanged inputs, separate splits, per-group scores and paired bootstrap intervals.

| Test perturbation | Queries | Original Recall@5 | Noisy Recall@5 | Rewritten Recall@5 |
| --- | ---: | ---: | ---: | ---: |
| Conversational wrapper | 76 | 68.77% | 66.09% | 67.45% |
| Typo | 81 | 71.99% | 62.98% | 69.25% |
| Both | 88 | 64.61% | 55.97% | 62.43% |
| All | 245 | 68.34% | 61.42% | 66.25% |

The rules changed 195 of 245 noisy queries. Evidence Recall@5 improved for 31, fell for five and stayed unchanged for 209. The paired mean gain over noisy inputs was 4.82 percentage points (95% interval +1.83 to +7.84, calculated before rounding). The development gain was 1.32 points (−2.15 to +5.10). The stress test excludes LLM editing, generation, cross-paper retrieval and unanswerable questions. Keep rewriting optional.

With the vector dependencies installed, run the following from the repository root. Choose `cpu`, `mps` or `cuda`. Checkpoints under `data/qasper/query-rewrite-v1` allow interrupted runs to resume. Use a fresh root for changes to the corpus or ranking pipeline.

```sh
python -m benchmarks.qasper download
python -m benchmarks.query_rewrite --device mps --output data/qasper/rewrite-results.json
```

## Local web cache

On a ten-paper, 600-passage library the first title-aware QA request took 14,258 ms, including local model loading. The next 100 identical requests all returned the same cited answer and passages. Median HTTP latency on those hits was **1.09 ms** and nearest-rank P95 was **1.42 ms**. The measurement includes localhost HTTP transfer and JSON decoding. It excludes browser rendering. The process used local Apple MPS inference with model files already on disk.

Run `python -m benchmarks.web` against a freshly started [demo server](README.md#run-the-ten-paper-demo) before submitting that question. The script requires one cache miss and rejects any replay with changed content. See the [recorded run](benchmarks/web_results.json). Repeated inputs deliberately exercise a warm cache. Real traffic hit rate, uncached steady-state latency and concurrent throughput require separate workload measurements.
