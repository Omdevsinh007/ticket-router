"""Test doubles shared by retrieval and API tests."""

from collections.abc import Sequence

from sklearn.feature_extraction.text import HashingVectorizer

from ticket_router.model.predict import Prediction


class HashingEmbedder:
    """Deterministic, offline embedder: L2-normalised hashed bag of words.

    Texts sharing words get similar vectors, so retrieval tests stay meaningful
    without downloading a real model.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim
        self._vec = HashingVectorizer(n_features=dim, alternate_sign=False, norm="l2")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self._vec.transform(list(texts)).toarray().tolist()


class FakePredictor:
    """Always returns the same predictions."""

    def __init__(self, queue: str = "Billing and Payments", priority: str = "high"):
        self.result = {
            "queue": Prediction(queue, 0.9),
            "priority": Prediction(priority, 0.6),
        }

    def predict(self, text: str) -> dict[str, Prediction]:
        return dict(self.result)
