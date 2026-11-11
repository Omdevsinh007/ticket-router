# Smart Support-Ticket Router

Routes customer-support tickets to the right **queue**, predicts their **priority**, and
finds **similar past tickets** with their answers.

**Stack:** scikit-learn · fastembed · Qdrant · FastAPI · Streamlit · Docker · GitHub Actions

<!-- DEMO GIF: docs/img/demo.gif -->

## How it works

```mermaid
flowchart LR
    UI[Streamlit] --> API[FastAPI]
    API --> M[scikit-learn<br/>TF-IDF + LogReg]
    API --> E[fastembed] --> Q[(Qdrant)]
```

Full diagrams: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Spec: [docs/SPEC.md](docs/SPEC.md).

## Results

Filled from `reports/metrics.json` after a real run. No invented numbers.

| Metric | Model | Baseline (most frequent) |
|---|---|---|
| Queue macro-F1 | – | – |
| Priority macro-F1 | – | – |
| Retrieval precision@5 (same queue) | – | n/a |
| API p95 latency (local CPU) | – | n/a |

## Quick start

```bash
uv sync                      # or: make setup
make data prepare train      # download, clean, train, evaluate
docker compose up -d qdrant
make index                   # embed + index train split
docker compose up -d --build # qdrant + api (:8000) + ui (:8501)
```

- Swagger: http://localhost:8000/docs
- UI: http://localhost:8501

Without `make`, run the `uv run …` command shown in each `Makefile` target.

## Development

```bash
make lint
make test                    # offline, fast
uv run python -m pytest -k clean_text   # one task's tests (task IDs in test docstrings)
```

## Data and license

Dataset: [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)
(CC BY-NC 4.0, non-commercial), English rows only. The data appears to be synthetic. The data is
downloaded at a pinned revision and never committed.
