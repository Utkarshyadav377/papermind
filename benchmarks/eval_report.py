"""Score a complete, paired PaperMind evaluation without scoring abstentions as faithful answers."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from .eval_data import entries, corpus
from .eval_run import METHODS
from .qasper import f1, order
from papermind.rewrite import clean
from papermind.rag import normalize


def retrieval(hits, gold, k=5):
    """Binary relevance, with duplicate paragraph hits consuming a rank without extra credit."""
    if k < 1:
        raise ValueError("K must be positive")
    gold = set(gold)
    if not gold:
        return None
    seen, ranks = set(), []
    for rank, key in enumerate(hits[:k], 1):
        if key in gold and key not in seen:
            ranks.append(rank)
            seen.add(key)
    ideal = sum(1 / math.log2(i+2) for i in range(min(k, len(gold))))
    return dict(recall=len(ranks)/len(gold), precision=len(ranks)/k,
                mrr=1/ranks[0] if ranks else 0, hit_rate=int(bool(ranks)),
                ndcg=sum(1/math.log2(i+1) for i in ranks)/ideal)


def ratio(n, d):
    return round(n/d, 6) if d else None


def latency(values):
    if not values:
        return None
    values = sorted(x * 1000 for x in values)
    result = dict(n=len(values), mean_ms=round(statistics.mean(values), 2))
    for p in (50, 95, 99):
        result[f"p{p}_ms"] = round(values[math.ceil(p*len(values)/100)-1], 2)
    return result


def system(rows, hourly_usd=0.):
    if not math.isfinite(hourly_usd) or hourly_usd < 0:
        raise ValueError("Supply a nonnegative compute rate")
    n = len(rows)
    good = [r for r in rows if "error" not in r]
    seconds = sum(r["seconds"] for r in rows)
    return dict(requests=n, errors=n-len(good), error_rate=ratio(n-len(good), n),
                latency=latency([r["seconds"] for r in rows]),
                retrieval=latency([r["retrieval_s"] for r in good]),
                ttft=latency([r["ttft"] for r in good if r["ttft"] is not None]),
                serial_rps=ratio(n, seconds), cache_hits=sum(r["cache_hit"] for r in good),
                cache_hit_rate=ratio(sum(r["cache_hit"] for r in good), len(good)),
                input_tokens=sum(r["input_tokens"] for r in good),
                output_tokens=sum(r["output_tokens"] for r in good),
                mean_tokens=ratio(sum(r["input_tokens"]+r["output_tokens"] for r in good), len(good)),
                external_api_usd_per_request=0, hourly_compute_usd=hourly_usd,
                estimated_compute_usd_per_request=ratio(seconds*hourly_usd, 3600*n) if hourly_usd else None)


def fingerprint(case, row):
    return order(json.dumps([case["id"], case["question"], case["reference_answer"],
                             row["answer"], row["citations"]], sort_keys=True))


FIELDS = ("claims", "supported", "cited_claims", "valid_citations", "relevant", "correct")


def read_labels(path):
    if path.suffix == ".json":
        return json.loads(path.read_text())
    labels = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = row["fingerprint"]
            if key in labels:
                raise ValueError("Duplicate assessment")
            labels[key] = {k: int(row[k]) for k in FIELDS}
    return labels


def audit_label(label, citations):
    claims, supported, cited, valid, relevant, correct = (label[k] for k in FIELDS)
    if (any(type(v) is not int for v in label.values()) or not 0 <= cited <= supported <= claims
            or claims == 0 or not 0 <= valid <= citations or bool(valid) != bool(cited)
            or not 0 <= correct <= relevant <= 1):
        raise ValueError("Invalid claim or answer assessment")


def evaluate(pairs, labels, k):
    scores, judgments, positives = [], [], []
    abstain = Counter()
    for case, row in pairs:
        gold = case["expected_citations"]
        rank = retrieval(row["hits"], gold, k)
        if rank is not None:
            scores.append(rank)
            positives.append(0 if row["abstained"] else f1(row["answer"], case["reference_answer"]))
        abstain[bool(gold), row["abstained"]] += 1
        if not row["abstained"] and labels is not None:
            label = labels[fingerprint(case, row)]
            audit_label(label, len(row["citations"]))
            if not gold and label["correct"]:
                raise ValueError("Returned an answer where abstention was required")
            judgments.append(dict(label, citations=len(row["citations"])))
    tp, fn = abstain[True, False], abstain[True, True]
    tn, fp = abstain[False, True], abstain[False, False]
    gen = dict(answers=tp+fp, positives=tp+fn, negatives=tn+fp, false_abstentions=fn,
               abstention_accuracy=ratio(tn+tp, len(pairs)), negative_withhold_rate=ratio(tn, tn+fp),
               explicit_unknown_on_negative=sum(not c["expected_citations"] and r["reason"] == "insufficient_evidence"
                                                for c, r in pairs),
               token_f1=ratio(sum(positives), len(positives)))
    if labels is not None:
        totals = Counter()
        for label in judgments:
            totals.update(label)
        gen.update(counts=dict(totals), faithfulness=ratio(totals["supported"], totals["claims"]),
                   hallucination_rate=ratio(totals["claims"]-totals["supported"], totals["claims"]),
                   answer_relevance=ratio(totals["relevant"], len(judgments)),
                   answer_correctness=ratio(totals["correct"], tp+fn),
                   correctness_when_answered=ratio(totals["correct"], len(judgments)),
                   citation_precision=ratio(totals["valid_citations"], totals["citations"]),
                   citation_completeness=ratio(totals["cited_claims"], totals["claims"]))
    metrics = {m: ratio(sum(r[m] for r in scores), len(scores))
               for m in ("recall", "precision", "mrr", "ndcg", "hit_rate")}
    return dict(retrieval=metrics, generation=gen)


def load_rows(folder, split, cases):
    meta = json.loads((folder/"run.json").read_text())
    if meta["dataset"] != order(json.dumps(cases)) or meta["split"] != split:
        raise ValueError("Dataset mismatch")
    rows = {method: [] for method in METHODS}
    for case in cases:
        for method in METHODS:
            path = folder / f"{case['id']}-{method}.json"
            row = json.loads(path.read_text())
            if (row["run_id"], row["id"], row["method"]) != (meta["run_id"], case["id"], method):
                raise ValueError(f"Incompatible checkpoint {path}")
            if "error" not in row:
                if row["abstained"] == bool(row["citations"]) or any(
                    not any(c["id"] == h["id"] and c["quote"] in normalize(h["text"])
                            for h in row["context"]) for c in row["citations"]):
                    raise ValueError(f"Invalid citation {path}")
            rows[method].append(row)
    return meta, rows


def report(folder, split, labels, k=5, hourly_usd=0., audit=None, ledger=None):
    if not 1 <= k <= 5:
        raise ValueError("The runner records five results. Use K from 1 to 5.")
    cases = entries(split, list(corpus(split)))
    meta, rows = load_rows(folder, split, cases)
    build = json.loads((folder/"build.json").read_text())
    output = dict(run=meta, index=build, k=k, questions=len(cases),
                  rewrites=sum(clean(c["question"]) != c["question"] for c in cases),
                  indexed_chunks_per_second=ratio(meta["sync"]["embedded"], meta["indexing_s"]),
                  methods={})
    reviews = {}
    observations = []
    for method, records in rows.items():
        pairs = [(c, r) for c, r in zip(cases, records, strict=True) if "error" not in r]
        for c, r in pairs:
            if ledger:
                observations.append(dict(method=method, id=c["id"], expected=c["expected_citations"],
                    hits=r["hits"], abstained=r["abstained"], reason=r["reason"],
                    audit_id=None if r["abstained"] else fingerprint(c, r),
                    elapsed_ms=round(r["seconds"]*1000, 3), tokens=r["input_tokens"]+r["output_tokens"]))
            if not r["abstained"]:
                key = fingerprint(c, r)
                reviews[key] = [key, c["id"], c["question"], c["reference_answer"],
                                r["answer"], json.dumps(r["citations"], ensure_ascii=False)]
        output["methods"][method] = dict(system=system(records, hourly_usd),
                                          **evaluate(pairs, labels, k))
        output["methods"][method]["categories"] = {
            cat: evaluate([(c, r) for c, r in pairs if c["category"] == cat], labels, k)
            for cat in sorted({c["category"] for c in cases})}
    if ledger:
        with ledger.open("w") as f:
            for item in observations:
                print(json.dumps(item, separators=(",", ":")), file=f)
    if audit:
        with audit.open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["fingerprint", "id", "question", "reference", "answer", "citations", *FIELDS])
            for review in reviews.values():
                writer.writerow(review + [""]*len(FIELDS))
    if labels is not None and set(labels) != set(reviews):
        raise ValueError("Stale or missing answer assessments")
    output["distinct_answers_to_review"] = len(reviews)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/eval/staged"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--hourly-usd", type=float, default=0.)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = read_labels(args.labels) if args.labels else None
    data = report(args.folder/args.split, args.split, labels, args.k, args.hourly_usd, args.audit, args.ledger)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
