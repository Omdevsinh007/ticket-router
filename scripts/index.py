"""Embed the train split into Qdrant, then report precision@5 on the test split.

Usage: ``docker compose up -d qdrant && uv run python scripts/index.py``
"""

import time

import pandas as pd
from qdrant_client import QdrantClient

from ticket_router.config import get_settings
from ticket_router.model.evaluate import write_metrics
from ticket_router.retrieval.embed import FastEmbedEmbedder
from ticket_router.retrieval.index import ensure_collection, index_tickets
from ticket_router.retrieval.search import precision_at_k

K = 5


def main() -> None:
    s = get_settings()
    df = pd.read_pickle(s.processed_path)
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]

    api_key = s.qdrant_api_key.get_secret_value() if s.qdrant_api_key else None
    client = QdrantClient(url=s.qdrant_url, api_key=api_key, timeout=60)
    embedder = FastEmbedEmbedder(s.embedding_model, s.embedding_dim, s.embedding_cache_dir)

    created = ensure_collection(client, s.collection_name, s.embedding_dim, recreate=True)
    print(f"collection '{s.collection_name}' {'created' if created else 'exists'}")

    start = time.perf_counter()
    n = index_tickets(client, embedder, train, s.collection_name, progress=True)
    index_seconds = round(time.perf_counter() - start, 1)
    print(f"indexed {n} train tickets in {index_seconds}s")

    start = time.perf_counter()
    p_at_k = precision_at_k(client, embedder, test, s.collection_name, k=K)
    eval_seconds = round(time.perf_counter() - start, 1)
    print(f"precision@{K} (same queue) on {len(test)} test tickets: {p_at_k:.3f}")

    write_metrics(
        {
            "retrieval": {
                f"precision_at_{K}": p_at_k,
                "indexed_points": n,
                "test_queries": len(test),
                "embedding_model": s.embedding_model,
                "index_seconds": index_seconds,
                "eval_seconds": eval_seconds,
            }
        },
        s.reports_dir / "metrics.json",
    )


if __name__ == "__main__":
    main()
