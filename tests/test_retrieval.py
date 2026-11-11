import pytest
from qdrant_client import QdrantClient

from tests.fakes import HashingEmbedder
from ticket_router.data.load import load_tickets
from ticket_router.data.preprocess import add_text_column, split_data
from ticket_router.retrieval.index import ensure_collection, index_tickets
from ticket_router.retrieval.search import SimilarHit, precision_at_k, search_similar

COLLECTION = "tickets_test"
PAYLOAD_KEYS = {"subject", "body", "answer", "queue", "priority", "type"}


@pytest.fixture
def qdrant():
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def embedder():
    return HashingEmbedder(dim=384)


@pytest.fixture
def df(sample_csv):
    return split_data(add_text_column(load_tickets([sample_csv])), 0.2, 42)


@pytest.fixture
def indexed(qdrant, embedder, df):
    ensure_collection(qdrant, COLLECTION, embedder.dim)
    index_tickets(qdrant, embedder, df[df["split"] == "train"], COLLECTION, batch_size=7)
    return qdrant


# --- T3.2 index -------------------------------------------------------------


def test_ensure_collection_creates_once(qdrant):
    """T3.2: first call creates the collection, second call is a no-op."""
    assert ensure_collection(qdrant, COLLECTION, 384) is True
    assert ensure_collection(qdrant, COLLECTION, 384) is False
    assert qdrant.collection_exists(COLLECTION)


def test_index_upserts_all_rows(qdrant, embedder, df):
    """T3.2: every row becomes one point (batches smaller than the data)."""
    ensure_collection(qdrant, COLLECTION, embedder.dim)
    n = index_tickets(qdrant, embedder, df, COLLECTION, batch_size=4)
    assert n == len(df)
    assert qdrant.count(COLLECTION, exact=True).count == len(df)


def test_index_is_idempotent(qdrant, embedder, df):
    """T3.2: re-indexing the same rows does not create duplicates (ids = ticket_id)."""
    ensure_collection(qdrant, COLLECTION, embedder.dim)
    index_tickets(qdrant, embedder, df, COLLECTION)
    index_tickets(qdrant, embedder, df, COLLECTION)
    assert qdrant.count(COLLECTION, exact=True).count == len(df)


def test_payload_fields_present(indexed, df):
    """T3.2: point payload carries the fields the API returns."""
    tid = int(df[df["split"] == "train"]["ticket_id"].iloc[0])
    point = indexed.retrieve(COLLECTION, ids=[tid], with_payload=True)[0]
    assert set(point.payload) == PAYLOAD_KEYS


# --- T3.3 search -------------------------------------------------------------


def test_search_returns_top_k_sorted(indexed, embedder):
    """T3.3: k hits, sorted by descending score."""
    hits = search_similar(indexed, embedder, "refund payment invoice", COLLECTION, top_k=5)
    assert len(hits) == 5
    assert all(isinstance(h, SimilarHit) for h in hits)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_finds_near_duplicate_first(indexed, embedder, df):
    """T3.3: querying with an indexed ticket's text returns that ticket first."""
    row = df[df["split"] == "train"].iloc[3]
    hits = search_similar(indexed, embedder, row["text"], COLLECTION, top_k=3)
    assert hits[0].ticket_id == int(row["ticket_id"])
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)


def test_search_queue_filter(indexed, embedder):
    """T3.3: with a queue filter every hit belongs to that queue."""
    hits = search_similar(indexed, embedder, "error", COLLECTION, top_k=5, queue="Human Resources")
    assert hits
    assert {h.payload["queue"] for h in hits} == {"Human Resources"}


def test_precision_at_k_range_and_value(indexed, embedder, df):
    """T3.3: precision@k on the fixture test split is in [0, 1] and >= 0.5 with the fake."""
    p = precision_at_k(indexed, embedder, df[df["split"] == "test"], COLLECTION, k=5)
    assert 0.5 <= p <= 1.0


# --- review fixes -------------------------------------------------------------


def test_ensure_collection_recreate_drops_stale_points(qdrant, embedder, df):
    """T3.2 (review I1): recreate=True starts from an empty collection."""
    ensure_collection(qdrant, COLLECTION, embedder.dim)
    index_tickets(qdrant, embedder, df, COLLECTION)
    assert ensure_collection(qdrant, COLLECTION, embedder.dim, recreate=True) is True
    assert qdrant.count(COLLECTION, exact=True).count == 0


def test_ensure_collection_dim_mismatch_recreates(qdrant):
    """T3.2 (review I1): an existing collection with another vector size is rebuilt."""
    ensure_collection(qdrant, COLLECTION, 8)
    assert ensure_collection(qdrant, COLLECTION, 384) is True
    info = qdrant.get_collection(COLLECTION)
    assert info.config.params.vectors.size == 384
