"""Similar-ticket search and the precision@k retrieval metric."""

from dataclasses import dataclass

import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from ticket_router.retrieval.embed import Embedder


@dataclass(frozen=True)
class SimilarHit:
    ticket_id: int
    score: float
    payload: dict


def _queue_filter(queue: str | None) -> Filter | None:
    if queue is None:
        return None
    return Filter(must=[FieldCondition(key="queue", match=MatchValue(value=queue))])


def search_vector(
    client: QdrantClient,
    vector: list[float],
    collection: str,
    top_k: int = 5,
    queue: str | None = None,
) -> list[SimilarHit]:
    """Top-k nearest points to ``vector`` (optionally only within ``queue``)."""
    res = client.query_points(
        collection,
        query=vector,
        query_filter=_queue_filter(queue),
        limit=top_k,
        with_payload=True,
    )
    return [SimilarHit(int(p.id), float(p.score), dict(p.payload or {})) for p in res.points]


def search_similar(
    client: QdrantClient,
    embedder: Embedder,
    text: str,
    collection: str,
    top_k: int = 5,
    queue: str | None = None,
) -> list[SimilarHit]:
    """Embed ``text`` and return the ``top_k`` most similar indexed tickets."""
    return search_vector(client, embedder.embed([text])[0], collection, top_k, queue)


def precision_at_k(
    client: QdrantClient,
    embedder: Embedder,
    df_test: pd.DataFrame,
    collection: str,
    k: int = 5,
    batch_size: int = 256,
) -> float:
    """Mean fraction of the top-k retrieved tickets that share the query ticket's queue."""
    if df_test.empty:
        return 0.0
    scores = []
    for start in range(0, len(df_test), batch_size):
        batch = df_test.iloc[start : start + batch_size]
        vectors = embedder.embed(batch["text"].tolist())
        for queue, vec in zip(batch["queue"], vectors, strict=True):
            hits = search_vector(client, vec, collection, top_k=k)
            scores.append(sum(h.payload.get("queue") == queue for h in hits) / k)
    return sum(scores) / len(scores)
