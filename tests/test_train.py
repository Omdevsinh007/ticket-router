import json

import pytest
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from ticket_router.data.load import load_tickets
from ticket_router.data.preprocess import add_text_column, split_data
from ticket_router.model.train import TARGETS, build_pipeline, save_models, train_models


@pytest.fixture
def prepared(sample_csv):
    return split_data(add_text_column(load_tickets([sample_csv])), 0.2, 42)


def test_pipeline_fits_and_predicts_known_labels(prepared):
    """T2.1: a fitted pipeline predicts only labels it was trained on."""
    pipe = build_pipeline()
    assert isinstance(pipe, Pipeline)
    pipe.fit(prepared["text"], prepared["queue"])
    preds = set(pipe.predict(["refund my double payment", "server error after update"]))
    assert preds <= set(prepared["queue"])


def test_queue_macro_f1_sanity(prepared):
    """T2.1: on the tiny fixture the pipeline learns the queues (train-set macro-F1 >= 0.8).

    This is a smoke check that learning happens, not a generalisation metric.
    """
    pipe = build_pipeline().fit(prepared["text"], prepared["queue"])
    score = f1_score(prepared["queue"], pipe.predict(prepared["text"]), average="macro")
    assert score >= 0.8


def test_train_models_uses_train_split_only(prepared):
    """T2.1: one model per target, fitted on train rows only."""
    df = prepared.copy()
    df.loc[df["split"] == "test", ["queue", "priority"]] = "LEAK"
    models = train_models(df)
    assert set(models) == set(TARGETS)
    for target in TARGETS:
        assert "LEAK" not in models[target].classes_


def test_save_models_writes_files(prepared, tmp_path):
    """T2.1: save writes one joblib per target plus metadata.json."""
    models = train_models(prepared)
    save_models(models, tmp_path, {"rows": len(prepared)})
    assert (tmp_path / "queue.joblib").is_file()
    assert (tmp_path / "priority.joblib").is_file()
    assert json.loads((tmp_path / "metadata.json").read_text())["rows"] == len(prepared)
