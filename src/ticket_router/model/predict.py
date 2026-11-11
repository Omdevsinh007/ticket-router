"""Load the trained pipelines once and predict queue + priority with a confidence score."""

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from ticket_router.data.preprocess import clean_text
from ticket_router.model.train import TARGETS


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


class ModelsNotFoundError(FileNotFoundError):
    """Raised when the model files are missing (run ``make train``)."""


class Predictor:
    def __init__(self, models: dict[str, Pipeline]):
        self.models = models

    @classmethod
    def from_dir(cls, models_dir: Path) -> "Predictor":
        paths = {t: Path(models_dir) / f"{t}.joblib" for t in TARGETS}
        missing = [str(p) for p in paths.values() if not p.is_file()]
        if missing:
            raise ModelsNotFoundError(f"Missing model files: {missing}. Run `make train`.")
        return cls({t: joblib.load(p) for t, p in paths.items()})

    def predict(self, text: str) -> dict[str, Prediction]:
        """Clean ``text`` and return the top label and its probability for every target."""
        cleaned = [clean_text(text)]
        out = {}
        for target, model in self.models.items():
            proba = model.predict_proba(cleaned)[0]
            best = int(proba.argmax())
            out[target] = Prediction(str(model.classes_[best]), float(proba[best]))
        return out
