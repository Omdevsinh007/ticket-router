"""Train both classifiers, evaluate them against a baseline and write reports.

Usage: ``uv run python scripts/train.py``
Outputs: ``models/{queue,priority}.joblib``, ``models/metadata.json``,
``reports/metrics.json``, ``reports/confusion_{queue,priority}.png``.
"""

import platform
import time
from datetime import UTC, datetime

import pandas as pd
import sklearn

from ticket_router.config import get_settings
from ticket_router.data.preprocess import prepare
from ticket_router.model.evaluate import (
    evaluate_baseline,
    evaluate_model,
    plot_confusion,
    write_metrics,
)
from ticket_router.model.train import TARGETS, save_models, train_models


def main() -> None:
    s = get_settings()
    if s.processed_path.exists():
        df = pd.read_pickle(s.processed_path)
    else:
        df = prepare(s)
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    print(f"rows: {len(df)} (train {len(train)}, test {len(test)})")

    start = time.perf_counter()
    models = train_models(df, random_state=s.random_state)
    train_seconds = round(time.perf_counter() - start, 1)
    print(f"trained {len(models)} models in {train_seconds}s")

    metrics = {}
    for target in TARGETS:
        model_m = evaluate_model(models[target], test["text"], test[target])
        base_m = evaluate_baseline(train["text"], train[target], test["text"], test[target])
        metrics[target] = {"model": model_m, "baseline": base_m}
        plot_confusion(
            model_m["confusion"],
            model_m["labels"],
            s.reports_dir / f"confusion_{target}.png",
            title=f"{target} — TF-IDF + LogisticRegression (test split)",
        )
        print(
            f"{target:9s} macro-F1 model={model_m['macro_f1']:.3f} "
            f"baseline={base_m['macro_f1']:.3f} accuracy={model_m['accuracy']:.3f}"
        )

    metrics["dataset"] = {
        "rows": len(df),
        "train_rows": len(train),
        "test_rows": len(test),
        "revision": s.hf_revision,
        "sample_size": s.sample_size,
    }
    write_metrics(metrics, s.reports_dir / "metrics.json")
    save_models(
        models,
        s.models_dir,
        {
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "train_seconds": train_seconds,
            **metrics["dataset"],
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
    )
    print(f"saved models to {s.models_dir}/ and reports to {s.reports_dir}/")


if __name__ == "__main__":
    main()
