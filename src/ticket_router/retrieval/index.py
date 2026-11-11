"""Create the Qdrant collection and upsert ticket vectors with their payload."""

import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from ticket_router.retrieval.embed import Embedder

PAYLOAD_FIELDS = ("subject", "body", "answer", "queue", "priority", "type")


def ensure_collection(client: QdrantClient, name: str, dim: int, recreate: bool = False) -> bool:
    """Create a cosine collection of size ``dim``. Returns True if (re)created.

    An existing collection is dropped first when ``recreate`` is set (removes stale points from
    an earlier split) or when its vector size differs from ``dim`` (embedding model changed).
    """
    if client.collection_exists(name):
        size = client.get_collection(name).config.params.vectors.size
        if not recreate and size == dim:
            return False
        client.delete_collection(name)
    client.create_collection(name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
    return True


def index_tickets(
    client: QdrantClient,
    embedder: Embedder,
    df: pd.DataFrame,
    collection: str,
    batch_size: int = 256,
    progress: bool = False,
) -> int:
    """Embed ``df['text']`` and upsert one point per row (id = ``ticket_id``). Idempotent."""
    total = 0
    for start in range(0, len(df), batch_size):
        batch = df.iloc[start : start + batch_size]
        vectors = embedder.embed(batch["text"].tolist())
        points = [
            PointStruct(
                id=int(row.ticket_id),
                vector=vec,
                payload={f: getattr(row, f) for f in PAYLOAD_FIELDS},
            )
            for row, vec in zip(batch.itertuples(index=False), vectors, strict=True)
        ]
        client.upsert(collection, points=points, wait=True)
        total += len(points)
        if progress:
            print(f"\rindexed {total}/{len(df)}", end="", flush=True)
    if progress:
        print()
    return total
