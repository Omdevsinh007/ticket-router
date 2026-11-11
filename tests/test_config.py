from pathlib import Path

from ticket_router.config import Settings


def test_defaults():
    """T0.1: default settings match the spec."""
    s = Settings(_env_file=None)
    assert s.collection_name == "tickets"
    assert s.embedding_dim == 384
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.random_state == 42
    assert s.test_size == 0.2
    assert s.raw_paths == [
        Path("data/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv"),
        Path("data/raw/dataset-tickets-multi-lang-4-20k.csv"),
    ]


def test_env_override(monkeypatch):
    """T0.1: TR_-prefixed env vars override defaults."""
    monkeypatch.setenv("TR_COLLECTION_NAME", "x")
    monkeypatch.setenv("TR_SAMPLE_SIZE", "500")
    s = Settings(_env_file=None)
    assert s.collection_name == "x"
    assert s.sample_size == 500
