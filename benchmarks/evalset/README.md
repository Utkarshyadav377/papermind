# PaperMind evaluation protocol

**Review status** — 200 original AI-authored questions, pending independent human review. All evidence pointers resolve against [QASPER v0.3](https://huggingface.co/datasets/allenai/qasper) by [Dasigi et al.](https://aclanthology.org/2021.naacl-main.365/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We use the supplied paper text, normalize whitespace, number paragraphs and add new questions and annotations. The references are distinct from the human QASPER labels. The source texts and model output remain in ignored local files.

[Results](../../BENCHMARKS.md#six-way-rag-evaluation) · [Development questions](dev.tsv) · [Test questions](test.tsv) · [Aggregate metrics](results.json) · [Per-request measurements](observations.jsonl)

## Dataset and review

| Category | Development | Held-out | Total |
| --- | ---: | ---: | ---: |
| Direct factual | 20 | 20 | 40 |
| Conceptual | 15 | 15 | 30 |
| Mathematical | 10 | 10 | 20 |
| Multi-paper comparison | 15 | 15 | 30 |
| Multi-hop | 10 | 10 | 20 |
| Experimental results | 10 | 10 | 20 |
| Unanswerable | 10 | 10 | 20 |
| Ambiguous and adversarial | 5 + 5 | 5 + 5 | 20 |
| Total | 100 | 100 | 200 |

The two splits use disjoint sets of ten papers each, all outside the earlier 500-paper benchmark. There are ten papers per search index. The retriever receives the question only. Only scoring and review use the reference fields. Choose settings using development data and freeze them before running test. The published test set is now a regression suite. Use fresh data to confirm any optimization inspired by these findings.

TSV rows contain category, source pointers, question and reference answer. For example, `k6` resolves through [the paper map](../eval_data.py) to `1808.10059#p6`, the seventh nonempty paragraph in QASPER full-text order. Multiple pointers denote required evidence. A trailing minus denotes the source scope of a negative example. The JSONL export expands every row into a stable split and row ID, category, question, reference answer, relevant paper IDs, supporting passages including section and text, expected citation IDs and review status. Questions requiring abstention use `UNKNOWN` with empty evidence and citations. Adversarial cases have an answer despite a misleading instruction. Ambiguous cases require abstention. Mathematical items cover arithmetic and derived quantities.

From the repository root, use the project environment and install `requirements-rag.txt` to run all stages.

```sh
python -m benchmarks.qasper download
python -m benchmarks.eval_data
python -m benchmarks.eval_review
```

This creates `data/eval/dev.jsonl`, `test.jsonl` and `review.html`. Open the HTML locally. Check source identity, category, completeness of evidence, numeric work and the answer. Check absence across the corpus for negatives. Use **Needs revision** for incomplete evidence or ambiguous references. Export decisions before closing. To resume, load the exported file. Keep reviewer identity private. The checker validates content fingerprints, distinct decisions and reviewer names. It cannot authenticate reviewers. Fix disputed TSV records and re-export before sign-off. Any dataset change invalidates the corresponding run.

```sh
python -m benchmarks.eval_review --check data/eval/reviews.json --approved-dir data/eval/approved
```

The command fails with any pending, revised, missing, duplicate or stale decision. Only a fully approved review creates the two approved JSONL files. Use a new destination for each export.

## Reproduce a run

```sh
python -m benchmarks.eval_run --split dev --device mps
python -m benchmarks.eval_report --split dev --output data/eval/dev-results.json
python -m benchmarks.eval_run --split test --device mps
python -m benchmarks.eval_report --split test --output data/eval/test-results.json --audit data/eval/answers.tsv
```

Use `cpu` or `cuda` where appropriate. Set `HF_HUB_OFFLINE=1` after caching the model revisions. The runner starts separate retrieval and generation processes to fit the local memory budget. Set `--stage retrieve` or `--stage generate` to run an individual stage. Checkpoints under `data/eval/staged` preserve the original measurements on resume. Pass the same fresh `--folder` to both commands for a new trial or changed implementation. A compatible checkpoint is skipped, including an error observation. The report requires all six records per question. Use `--k` from 1 to 5 for retrieval metrics. Generation always uses up to five passages.

Each paper is divided at paragraph boundaries and then chunked at 160 tokens with 20-token overlap. The same questions, candidate corpus, Qwen2.5-1.5B-Instruct prompt, 4096-token input budget, 160-token output cap and verification rules apply to every method. Each stage shuffles the question and method order with seed 2026.

1. BM25 uses SQLite FTS5.
2. Dense search uses BGE-small and in-memory Qdrant cosine similarity.
3. Hybrid fuses up to 30 from each method with reciprocal rank fusion at k = 60.
4. Reranking applies MS MARCO MiniLM-L-6-v2 to 20 fused candidates with the existing diversity selection.
5. Rewriting applies the Phase 8 rules to the retrieval query and retains the original question for generation.
6. The final variant adds the title before each candidate during cross-encoder scoring and restores the source text before generation. It was specified before running the held-out comparison. The CLI equivalent is `ask --reranker minilm --rewrite --rerank-titles` on a matching index.

## Scoring and answer audit

The 85 answerable questions contribute macro-averaged retrieval metrics. Each distinct expected paragraph earns credit once even when several chunks overlap it. Additional hits consume ranks. Recall divides matches by reference paragraphs. Precision divides by K even for short lists. MRR is truncated at K with zero for misses. Binary nDCG discounts by log2(rank + 1). Hit rate counts any match. Alternative supporting paragraphs are possible, so the annotated set can undercount retrieval.

The default report includes normalized token F1, abstention and system results. Semantic judgments require an audit. The published audit is a single assistant assessment of 38 distinct returned answer and citation combinations, covering all 87 accepted responses. It is exploratory. Reviewers should independently inspect the exported TSV without method names. Review the supplied quote and, where necessary, the corresponding local context. Repeated identical question, reference, answer and citation combinations share a decision. Raw drafts rejected by the verifier are not user-visible answers.

Fill in the six integer fields after the citation column. Count separate factual propositions, including the implied subject of short numeric answers. A number copied from the wrong metric does not support the requested quantity. A quoted fact can be supported yet fail to address the question.

| Field | Decision |
| --- | --- |
| claims | Number of substantive claims in the returned response |
| supported | Claims supported by the retrieved evidence |
| cited_claims | Claims supported by an attached citation |
| valid_citations | Citations supporting the associated claims |
| relevant | 1 if at least part of the requested information is addressed, otherwise 0 |
| correct | 1 for a complete, correct response to an answerable question, otherwise 0 |

```sh
python -m benchmarks.eval_report --split test --labels data/eval/answers.tsv --output data/eval/scored.json --ledger data/eval/ledger.jsonl
```

The checked-in [audit](answer_audit.json) uses fingerprints of the original outputs. Only reuse it with identical outputs. The report rejects missing or stale labels. Fresh inference may differ by platform. The [published ledger](observations.jsonl) permits offline recalculation of retrieval, audited counts and combined latency without redistributing paper text.

- Faithfulness is supported claims divided by all claims. Hallucination rate is the unsupported share. Citation precision divides valid citations by all citations. Completeness divides cited and supported claims by all claims. An empty denominator yields null.
- Relevance uses returned answers. Correctness uses all 85 answerable cases, counting false abstention as incorrect. Correctness conditional on returning an answer is reported separately. Abstention accuracy measures whether the pipeline made the expected answer or withhold decision, irrespective of answer correctness. Explicit generator abstention and validator rejection are separate.
- Latency adds each measured retrieval duration to the corresponding prompt preparation, generation and validation duration before computing nearest-rank percentiles. TTFT adds retrieval to the time until the first generated token reached the streamer. The UI returns a verified answer after generation. These are estimated paired service times. Startup, disk handoff and queueing are excluded. Serial RPS is the reciprocal of mean paired service time. It is not a concurrent load test.
- Prompt and output counts are generator tokens, including emitted stop tokens. No response cache was enabled. External inference API cost is zero for local models. Pass a positive `--hourly-usd` to estimate compute cost per query from measured service time. Without a hardware rate, that cost remains null. Failed requests count toward error rate and elapsed time. Quality aggregates exclude failed requests and report their denominators.
