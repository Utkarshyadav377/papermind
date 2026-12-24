"""Time identical HTTP requests to an idle, freshly started local demo."""
import argparse
import json
import math
import statistics
from time import perf_counter
from urllib.request import Request, urlopen


def measure(url, repeats):
    if repeats < 1:
        raise ValueError("At least one repeat is required")
    payload = dict(question="Why is launching a slot tagger for a new assistant domain expensive?",
                   mode="ask", method="reranked", limit=5)
    req = Request(url + "/api/query", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    warm = []
    for i in range(repeats + 1):
        start = perf_counter()
        with urlopen(req, timeout=180) as response:
            row = json.load(response)
        elapsed = 1000 * (perf_counter() - start)
        if row.pop("cached") != bool(i):
            raise ValueError("Expected one miss then only hits. Restart the demo before measuring.")
        row.pop("elapsed_ms")
        if not i:
            cold, baseline = elapsed, row
            if row["abstained"] or not row["citations"]:
                raise ValueError("The demo question needs a cited answer")
        else:
            if row != baseline:
                raise ValueError("Response changed on replay")
            warm.append(elapsed)
    return dict(request=payload, first_ms=round(cold, 2), hits=repeats, misses=1,
                median_hit_ms=round(statistics.median(warm), 2),
                p95_hit_ms=round(sorted(warm)[math.ceil(repeats*.95)-1], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(measure(args.url, args.repeats), indent=2))
