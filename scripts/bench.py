"""Measure POST /tickets/route latency against a running API.

Usage: ``uv run python scripts/bench.py [--n 200] [--url http://localhost:8000]``
Sends ``n`` real test-split tickets sequentially after 5 warm-up calls and writes
p50/p95/mean latency to ``reports/metrics.json``.
"""

import argparse
import statistics
import time

import httpx
import pandas as pd

from ticket_router.client import call_api
from ticket_router.config import get_settings
from ticket_router.model.evaluate import write_metrics


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))
    return ordered[idx]


def main() -> None:
    s = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--url", default=s.api_url)
    args = parser.parse_args()

    df = pd.read_pickle(s.processed_path)
    test = df[df["split"] == "test"].sample(args.n, random_state=s.random_state)
    payloads = [
        {"subject": r.subject, "body": r.body[:10_000], "top_k": 5} for r in test.itertuples()
    ]

    with httpx.Client(timeout=30) as client:
        for p in payloads[:5]:
            call_api(args.url, p, client=client)
        latencies = []
        for p in payloads:
            start = time.perf_counter()
            call_api(args.url, p, client=client)
            latencies.append((time.perf_counter() - start) * 1000)

    result = {
        "requests": len(latencies),
        "p50_ms": round(percentile(latencies, 50), 1),
        "p95_ms": round(percentile(latencies, 95), 1),
        "mean_ms": round(statistics.mean(latencies), 1),
        "top_k": 5,
        "url": args.url,
    }
    print(result)
    write_metrics({"latency": result}, s.reports_dir / "metrics.json")


if __name__ == "__main__":
    main()
