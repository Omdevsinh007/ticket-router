import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from tests.fakes import FakePredictor, HashingEmbedder
from ticket_router.api import deps
from ticket_router.api.main import create_app
from ticket_router.config import Settings
from ticket_router.data.load import load_tickets
from ticket_router.data.preprocess import add_text_column
from ticket_router.retrieval.index import ensure_collection, index_tickets

COLLECTION = "tickets_api_test"
BILLING = "Billing and Payments"


class BrokenQdrant:
    """Stands in for an unreachable Qdrant server."""

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise ConnectionError("qdrant down")

        return fail


@pytest.fixture
def qdrant(sample_csv):
    client = QdrantClient(":memory:")
    emb = HashingEmbedder()
    df = add_text_column(load_tickets([sample_csv]))
    ensure_collection(client, COLLECTION, emb.dim)
    index_tickets(client, emb, df, COLLECTION)
    yield client
    client.close()


def make_client(predictor=None, qdrant=None) -> TestClient:
    app = create_app(Settings(_env_file=None, collection_name=COLLECTION))
    app.dependency_overrides[deps.get_predictor] = lambda: predictor
    app.dependency_overrides[deps.get_embedder] = lambda: HashingEmbedder()
    app.dependency_overrides[deps.get_qdrant] = lambda: qdrant if qdrant else BrokenQdrant()
    return TestClient(app)


@pytest.fixture
def client(qdrant):
    return make_client(FakePredictor(BILLING, "high"), qdrant)


BODY = {"subject": "Charged twice", "body": "I was charged twice, please refund my payment."}


# --- T4.1 -------------------------------------------------------------------


def test_health_ok(client):
    """T4.1: models + qdrant available -> status ok."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "models_loaded": True, "qdrant": "ok", "version": "0.1.0"}


def test_health_without_models(qdrant):
    """T4.1: API started before training still answers 200, but degraded."""
    r = make_client(None, qdrant).get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "degraded"
    assert r.json()["models_loaded"] is False


def test_health_qdrant_unavailable():
    """T4.1: unreachable qdrant -> degraded, qdrant 'unavailable'."""
    r = make_client(FakePredictor(), None).get("/health")
    assert r.json()["status"] == "degraded"
    assert r.json()["qdrant"] == "unavailable"


@pytest.mark.parametrize(
    "payload",
    [
        {"body": ""},
        {"body": "   "},
        {"body": "x", "top_k": 0},
        {"body": "x", "top_k": 21},
        {"body": "x" * 10_001},
        {"subject": "s" * 301, "body": "x"},
        {"subject": "no body"},
    ],
)
def test_request_validation(client, payload):
    """T4.1: invalid requests are rejected with 422."""
    assert client.post("/tickets/route", json=payload).status_code == 422


# --- T4.2 -------------------------------------------------------------------


def test_route_happy_path(client):
    """T4.2: predictions + top_k similar tickets, no warnings."""
    r = client.post("/tickets/route", json={**BODY, "top_k": 3})
    assert r.status_code == 200
    data = r.json()
    assert data["queue"] == {"label": BILLING, "confidence": 0.9}
    assert data["priority"] == {"label": "high", "confidence": 0.6}
    assert len(data["similar_tickets"]) == 3
    first = data["similar_tickets"][0]
    assert set(first) == {
        "ticket_id",
        "score",
        "subject",
        "body_preview",
        "answer",
        "queue",
        "priority",
    }
    assert first["queue"] == BILLING
    assert data["warnings"] == []


def test_route_without_subject(client):
    """T4.2: subject is optional."""
    r = client.post("/tickets/route", json={"body": "My salary was not paid this month"})
    assert r.status_code == 200
    assert len(r.json()["similar_tickets"]) == 5


def test_route_filter_by_queue(qdrant):
    """T4.2: filter_by_queue limits similar tickets to the predicted queue."""
    c = make_client(FakePredictor("Human Resources", "low"), qdrant)
    r = c.post("/tickets/route", json={**BODY, "filter_by_queue": True})
    hits = r.json()["similar_tickets"]
    assert hits
    assert {h["queue"] for h in hits} == {"Human Resources"}


def test_route_qdrant_unavailable():
    """T4.2: qdrant down -> still 200 with predictions, no similar tickets, one warning."""
    r = make_client(FakePredictor(), None).post("/tickets/route", json=BODY)
    assert r.status_code == 200
    data = r.json()
    assert data["queue"]["label"] == BILLING
    assert data["similar_tickets"] == []
    assert len(data["warnings"]) == 1


def test_route_503_without_models(qdrant):
    """T4.2: no trained models -> 503 with a hint."""
    r = make_client(None, qdrant).post("/tickets/route", json=BODY)
    assert r.status_code == 503
    assert "make train" in r.json()["detail"]


def test_body_preview_truncated_to_200(qdrant, sample_csv):
    """T4.2: body_preview is at most 200 characters."""
    long_body = "refund payment invoice " * 30
    client = QdrantClient(":memory:")
    emb = HashingEmbedder()
    df = add_text_column(load_tickets([sample_csv]))
    df.loc[0, "body"] = long_body
    ensure_collection(client, COLLECTION, emb.dim)
    index_tickets(client, emb, df, COLLECTION)
    r = make_client(FakePredictor(), client).post("/tickets/route", json=BODY)
    previews = [h["body_preview"] for h in r.json()["similar_tickets"]]
    assert all(len(p) <= 200 for p in previews)
    assert any(len(p) == 200 for p in previews)


# --- review fixes -------------------------------------------------------------


def test_route_collection_missing_gives_neutral_warning():
    """T4.2 (review I3): qdrant up but collection missing -> 200, [] and a neutral warning."""
    empty = QdrantClient(":memory:")
    r = make_client(FakePredictor(), empty).post("/tickets/route", json=BODY)
    assert r.status_code == 200
    assert r.json()["similar_tickets"] == []
    assert r.json()["warnings"] == ["Similar-ticket search is unavailable."]


def test_health_collection_missing():
    """T4.1 (review I3): health reports a missing collection as degraded."""
    r = make_client(FakePredictor(), QdrantClient(":memory:")).get("/health")
    assert r.json()["status"] == "degraded"
    assert r.json()["qdrant"] == "missing_collection"


@pytest.fixture
def offline_lifespan(monkeypatch):
    """Real lifespan, but with the offline embedder and an in-memory Qdrant."""
    from ticket_router.api import main

    monkeypatch.setattr(main, "FastEmbedEmbedder", lambda *a, **k: HashingEmbedder())
    monkeypatch.setattr(main, "QdrantClient", lambda *a, **k: QdrantClient(":memory:"))


@pytest.mark.parametrize("corrupt", [False, True])
def test_startup_without_usable_models(tmp_path, offline_lifespan, corrupt):
    """T4.1 (review I4): app starts with missing or corrupt model files; health 200, route 503."""
    if corrupt:
        (tmp_path / "queue.joblib").write_bytes(b"not a model")
        (tmp_path / "priority.joblib").write_bytes(b"not a model")
    app = create_app(Settings(_env_file=None, models_dir=tmp_path))
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["models_loaded"] is False
        assert c.post("/tickets/route", json=BODY).status_code == 503
