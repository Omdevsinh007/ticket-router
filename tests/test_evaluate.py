import json

import pytest

from ticket_router.data.load import load_tickets
from ticket_router.data.preprocess import add_text_column, split_data
from ticket_router.model.evaluate import (
    evaluate_baseline,
    evaluate_model,
    plot_confusion,
    write_metrics,
)
from ticket_router.model.train import build_pipeline

KEYS = {"macro_f1", "accuracy", "per_class", "labels", "confusion"}


@pytest.fixture
def data(sample_csv):
    df = split_data(add_text_column(load_tickets([sample_csv])), 0.2, 42)
    return df[df["split"] == "train"], df[df["split"] == "test"]


def test_evaluate_keys_and_ranges(data):
    """T2.2: metrics dict has the spec keys, sane ranges and a square confusion matrix."""
    train, test = data
    model = build_pipeline().fit(train["text"], train["queue"])
    m = evaluate_model(model, test["text"], test["queue"])
    assert set(m) == KEYS
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert 0.0 <= m["accuracy"] <= 1.0
    n = len(m["labels"])
    assert len(m["confusion"]) == n and all(len(row) == n for row in m["confusion"])
    assert sum(map(sum, m["confusion"])) == len(test)
    assert set(m["labels"]) <= set(m["per_class"])
    json.dumps(m)  # JSON-serialisable


def test_baseline_below_model_on_fixture(data):
    """T2.2: most-frequent baseline scores below the trained model."""
    train, test = data
    model = build_pipeline().fit(train["text"], train["queue"])
    base = evaluate_baseline(train["text"], train["queue"], test["text"], test["queue"])
    assert set(base) == KEYS
    assert base["macro_f1"] < evaluate_model(model, test["text"], test["queue"])["macro_f1"]


def test_plot_confusion_writes_png(tmp_path):
    """T2.2: a PNG file is written."""
    out = tmp_path / "cm.png"
    plot_confusion([[2, 1], [0, 3]], ["a", "b"], out, title="t")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_write_metrics_merges(tmp_path):
    """T2.2: writing metrics merges top-level keys into an existing JSON file."""
    path = tmp_path / "metrics.json"
    write_metrics({"queue": {"macro_f1": 0.5}}, path)
    write_metrics({"retrieval": {"precision_at_5": 0.7}}, path)
    data = json.loads(path.read_text())
    assert data == {"queue": {"macro_f1": 0.5}, "retrieval": {"precision_at_5": 0.7}}
