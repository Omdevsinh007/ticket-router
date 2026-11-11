import pytest

from ticket_router.data.load import load_tickets
from ticket_router.data.preprocess import add_text_column, split_data
from ticket_router.model.predict import ModelsNotFoundError, Prediction, Predictor
from ticket_router.model.train import save_models, train_models


@pytest.fixture
def models(sample_csv):
    df = split_data(add_text_column(load_tickets([sample_csv])), 0.2, 42)
    return train_models(df)


def test_predict_returns_both_targets(models):
    """T2.3: predict returns a Prediction for queue and priority."""
    out = Predictor(models).predict("I was charged twice, please refund my payment")
    assert set(out) == {"queue", "priority"}
    assert all(isinstance(p, Prediction) for p in out.values())
    assert out["queue"].label == "Billing and Payments"


def test_confidence_in_unit_interval(models):
    """T2.3: confidence is the top predict_proba value, so in (0, 1]."""
    out = Predictor(models).predict("server error after the software update")
    for p in out.values():
        assert 0.0 < p.confidence <= 1.0
        assert isinstance(p.confidence, float)


def test_predict_cleans_input(models):
    """T2.3: raw (uncleaned) input gives the same result as cleaned input."""
    pred = Predictor(models)
    assert pred.predict("  SERVER   ERROR after UPDATE ") == pred.predict(
        "server error after update"
    )


def test_from_dir_missing_raises(tmp_path):
    """T2.3: a directory without model files raises ModelsNotFoundError."""
    with pytest.raises(ModelsNotFoundError):
        Predictor.from_dir(tmp_path)


def test_predict_roundtrip_after_save(models, tmp_path):
    """T2.3: models saved to disk and loaded back predict the same."""
    save_models(models, tmp_path, {})
    text = "please refund the duplicate invoice payment"
    assert Predictor.from_dir(tmp_path).predict(text) == Predictor(models).predict(text)
