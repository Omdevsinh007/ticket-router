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
Owner's manual (how everything works and how to change it): [docs/HANDOFF.md](docs/HANDOFF.md).

## Results

From `reports/metrics.json` (run on 2026-11-11). Test split: 4,731 held-out English tickets
(23,654 total after deduplication, stratified 80/20 split, seed 42).

| Metric | Model | Baseline (most frequent) |
|---|---|---|
| Queue macro-F1 (10 classes) | **0.532** | 0.045 |
| Queue accuracy | 0.523 | – |
| Priority macro-F1 (3 classes) | **0.612** | 0.195 |
| Priority accuracy | 0.621 | – |
| Retrieval precision@5 (same queue, 18,923 indexed train tickets) | **0.460** | n/a |
| API latency, 200 sequential requests, top_k=5 (laptop CPU, Docker) | p50 **67 ms** · p95 **111 ms** | n/a |

Most queue errors are between *Technical Support*, *IT Support*, *Product Support* and
*Customer Service*. These queues share most of their vocabulary in this dataset. Distinct
queues such as Billing, HR and Service Outages score much higher.

![Queue confusion matrix](docs/img/confusion_queue.png)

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
by Tobias Bueck (CC BY-NC 4.0, non-commercial), English rows only. The data appears to be synthetic. The data is
downloaded at a pinned revision and never committed.
