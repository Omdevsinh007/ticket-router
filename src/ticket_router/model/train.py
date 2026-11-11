"""Build, fit and save the queue and priority classifiers."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TARGETS = ("queue", "priority")


def build_pipeline(random_state: int = 42) -> Pipeline:
    """TF-IDF (word 1-2 grams) followed by a class-balanced logistic regression."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100_000
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000, class_weight="balanced", random_state=random_state
                ),
            ),
        ]
    )


def train_models(df: pd.DataFrame, random_state: int = 42) -> dict[str, Pipeline]:
    """Fit one pipeline per target on the ``train`` split of ``df``."""
    train = df[df["split"] == "train"]
    return {
        target: build_pipeline(random_state).fit(train["text"], train[target]) for target in TARGETS
    }


def save_models(models: dict[str, Pipeline], models_dir: Path, metadata: dict) -> None:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    for target, model in models.items():
        joblib.dump(model, models_dir / f"{target}.joblib")
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
