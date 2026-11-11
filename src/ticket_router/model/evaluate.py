"""Classification metrics, a most-frequent baseline and confusion-matrix plots."""

import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def _to_jsonable(obj):
    return json.loads(json.dumps(obj, default=float))


def _metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict:
    labels = sorted(set(y_true) | set(y_pred))
    return _to_jsonable(
        {
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
            "per_class": classification_report(
                y_true, y_pred, labels=labels, output_dict=True, zero_division=0
            ),
            "labels": labels,
            "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        }
    )


def evaluate_model(model, texts: Sequence[str], y_true: Sequence[str]) -> dict:
    """Macro-F1, accuracy, per-class report, labels and confusion matrix for ``model``."""
    return _metrics(list(y_true), list(model.predict(texts)))


def evaluate_baseline(
    train_texts: Sequence[str],
    y_train: Sequence[str],
    test_texts: Sequence[str],
    y_test: Sequence[str],
) -> dict:
    """Same metrics for a classifier that always predicts the most frequent train label."""
    dummy = DummyClassifier(strategy="most_frequent").fit(list(train_texts), list(y_train))
    return _metrics(list(y_test), list(dummy.predict(list(test_texts))))


def plot_confusion(
    confusion: list[list[int]], labels: list[str], path: Path, title: str = ""
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = max(5, 0.7 * len(labels) + 2)
    fig, ax = plt.subplots(figsize=(size, size))
    ConfusionMatrixDisplay(confusion_matrix=np.asarray(confusion), display_labels=labels).plot(
        ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues"
    )
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_metrics(metrics: dict, path: Path) -> None:
    """Merge ``metrics`` (top-level keys) into the JSON file at ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = json.loads(path.read_text()) if path.exists() else {}
    current.update(_to_jsonable(metrics))
    path.write_text(json.dumps(current, indent=2))
