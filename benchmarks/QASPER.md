# Real-paper evaluation

PaperMind uses [QASPER v0.3](https://huggingface.co/datasets/allenai/qasper) by Dasigi et al. ([NAACL 2021](https://aclanthology.org/2021.naacl-main.365/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We normalize whitespace, sample question–paper pairs and split the released full text into passages. No PDFs are downloaded and no paper text is committed. Keep the local cache under the ignored data directory.

## Reproduce

From the repository root, install the QA dependencies and fetch the two public archives. The loader verifies SHA-256 checksums and reads the data files directly without running third-party code.

```sh
python -m pip install -r requirements-rag.txt
python -m benchmarks.qasper download
python -m benchmarks.qasper inspect
python -m benchmarks.qasper rank --models bm25 bge-small --device mps
python -m benchmarks.qasper ask --device mps
python -m benchmarks.qasper rank --models minilm bge-base e5-base bge-m3 --device mps
python -m benchmarks.qasper report --models bm25 bge-small minilm bge-base e5-base bge-m3 --with-qa
```

Use `--device cpu` or `--device cuda` where appropriate. Add `--split dev` for development-only rank, ask and report runs. Use `--models bm25 bge-small` to report just that comparison. Generation uses BGE-small regardless of which other retrievers have been evaluated. Inference runs locally. The first run for each model downloads its pinned revision. Set `HF_HUB_OFFLINE=1` for cached weights.

Neural retrieval and generation save per-question checkpoints under `data/qasper/`. Rerun the same command after an interruption. Use a fresh `--root` for a changed sampling rule, chunker or prompt. The cache is versioned manually. Model availability, memory and timing depend on hardware.

## Protocol

- The source paper is known. Each question searches only that paper. The benchmark evaluates paper-scoped QA. It does not test identifying a paper from a global index, PDF extraction or cross-paper reasoning.
- Use official development and test splits separately. Choose one question per paper with deterministic SHA-256 ordering and preference for more annotations. Allocate negatives first. Select 155 answerable and 45 unanswerable cases for development, then 245 and 55 for test. The splits share no paper IDs. Some generic question strings recur on different papers.
- Keep only questions with unanimous answerability among available annotations. An answerable case also needs at least one nonempty reference and one annotated evidence paragraph matching the full text. Evidence is the union of these matched paragraphs. Questions supported exclusively by figures or unmapped evidence are outside the sample. The fixed proportions are a sample design, not estimates of real-world prevalence.
- Use the original full-text section order, 150-token section-aware passages and up to 25 overlapping tokens. QASPER provides section and paragraph evidence without reliable PDF coordinates. Page and bounding box fields are null. Answer keys and evidence labels are excluded from the retrieval and generation inputs.
- Compare the same candidate passages per paper using SQLite FTS5 BM25 and cosine search in embedded Qdrant. Model revisions and prefixes come from the Phase 4 registry. On Apple Silicon the benchmark runs BGE-M3 in half precision with batches of 12 to reduce memory use. Other dense encoders use their default precision and batches of up to 32. Timings therefore describe the measured configurations. Rank ten passages and replay up to five BGE-small candidates through the unchanged Phase 5 generator. This isolates retrieval timing and lets interrupted generation resume.
- The development and test labels come from the original QASPER annotators. We did not collect new independent human ratings. Keep these test results frozen. Further tuning against observed failures needs fresh evaluation data.

## Metrics

- **Recall@5 and Recall@10** average the fraction of annotated paragraphs touched by the top chunks per answerable question. An overlapping paragraph counts once. A chunk can match just part of a paragraph, so this metric can credit a hit even when the exact answer span lies elsewhere in that paragraph.
- **Precision@5, MRR@10 and nDCG@10** use binary chunk relevance. Any overlap with annotated paragraphs makes a chunk relevant. MRR gives zero for a miss. nDCG uses the ideal ordering of relevant chunks for that paper.
- **Token F1 and exact match** use the best matching reference after lowercasing, removing ASCII punctuation and English articles and splitting on whitespace. Multi-span answers are joined with spaces. An abstention gets zero on answerable cases. F1 is lexical and can undervalue paraphrases. These are custom scores, not official QASPER leaderboard metrics.
- **Gold quote match** measures whether all cited sentences occur in annotated paragraphs among returned answers on positive cases. This checks attribution, not logical entailment. **False abstention** counts all withheld answers on positive cases.
- On negative cases report explicit evidence abstention, rejected generation and returned answers separately. A response rejected by a validation rule counts as withheld but does not earn credit as an explicit evidence abstention. The unsupported-answer rate uses only questions marked unanswerable.
- **Latency** covers per-query encoding and search with each paper already indexed. QA timing measures prompt preparation, generation and validation after warm-up. Estimated pipeline latency adds paired search and QA durations for each question before computing the median and nearest-rank P95. These measurements exclude download, indexing, model loading, service concurrency and remote network overhead.
- **Uncertainty** uses 95% Wilson intervals for binary outcomes and seeded percentile bootstrap intervals with 2,000 resamples for means. Model differences use paired per-question resampling against the first listed model. Intervals describe this sample under independent paper sampling assumptions. Template similarity, label noise and selection bias can broaden real-world uncertainty.

## Qualitative audit

Run `python -m benchmarks.qasper_review --split test` to print local review rows. Keep this output private because it contains text. The checked-in labels use fingerprints of the paper, question, model output, quote and reference answers. Use `python -m benchmarks.qasper_review --split test --labels benchmarks/qasper_labels.json` to reproduce counts from the original outputs. A change to those outputs requires fresh review.

The assistant compared each non-abstained answer with its quoted sentence and the available human references. This exploratory single-reviewer assessment is separate from automated metrics. Use the following precedence.

1. **Unsupported** if the answer adds a material claim, reverses a relationship or overstates what the cited sentence warrants.
2. **Correct** if supported and directly answering the question in agreement with at least one reference.
3. **Partial** if supported and addressing some of the requested information while leaving a material gap.
4. **Miss** if the cited text is consistent with the output but the output addresses a different issue or contradicts the requested information.

A question labeled unanswerable cannot receive credit as correct. The audit distinguishes a copied but irrelevant fact from an invented claim. The supported fraction alone does not establish QA quality. Replicate with blinded human review before using qualitative rates as public quality claims.

## Cross-encoder comparison

Install the Phase 5 dependencies and run the following from the repository root. Skip the first two commands if the archives and Phase 6 top-30 rankings are present.

```sh
python -m benchmarks.qasper download
python -m benchmarks.qasper_hybrid --device mps --output data/qasper/hybrid.json
python -m benchmarks.qasper_rerank --device mps
python -m benchmarks.rerank_report --device mps --output data/qasper/rerank.json
```

Choose the same device for scoring and reporting. Both commands accept `--models minilm bge-base bge-m3`. Scoring resumes from per-question files keyed by the model revision, device, question and ordered candidate IDs and text. Change the cache directory or version when changing the scoring implementation. Only aggregate metrics belong in Git.

Each model reranks the same Phase 6 fused top 20 per question. The report verifies the candidate identities after whitespace deduplication and checks for finite, descending scores. Baseline and reranked metrics use the first five hits. Each positive question contributes the fraction of unique annotated paragraphs covered. MRR@5 uses the reciprocal rank of the first annotated hit or zero. Precision@5 keeps a denominator of five when filtering removes passages. The paired bootstrap resamples the per-question difference from hybrid retrieval.

For each model we choose the highest raw score threshold preserving at least 95% of its unfiltered macro Recall@5 on answerable development queries. Each paragraph contributes only at its first match, weighted by the inverse number of gold paragraphs in that question. We freeze that threshold on test. The empty-result rate on the 55 unanswerable test questions measures how often filtering removes all candidates. It does not measure whether a generated answer would be correct. The retained recall target is a development choice and can change on new data.

Latency covers passage deduplication, pair tokenization, batched inference and sorting after a warm-up pair. It excludes initial retrieval, model loading and generation. The source paper is known and the passages are section-aware. Paper diversity, parent expansion, prompt packing and generation are outside these ranking metrics.
