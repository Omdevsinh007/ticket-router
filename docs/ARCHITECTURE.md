# Architecture

## Runtime (request path)

```mermaid
flowchart LR
    U[Agent in browser] --> UI[Streamlit UI<br/>:8501]
    C[API client] --> API
    UI -->|POST /tickets/route| API[FastAPI<br/>:8000]
    API --> P[Predictor<br/>queue.joblib + priority.joblib]
    API --> E[Embedder<br/>fastembed bge-small-en-v1.5]
    E --> S[search_similar]
    S -->|query_points + optional queue filter| Q[(Qdrant<br/>:6333<br/>collection: tickets)]
    P -->|predicted queue| S
```

1. The API validates the request with Pydantic (`TicketRequest`).
2. `Predictor` runs both pipelines, which yields a label and confidence for queue and for priority.
3. The text is embedded once. When `filter_by_queue` is true, the predicted queue becomes a
   payload filter.
4. Qdrant returns the top-k train tickets with their payloads, and the API maps them to
   `SimilarTicket`.
5. If Qdrant fails, steps 3–4 are skipped and a warning is added.

## Offline (training and indexing flow)

```mermaid
flowchart TD
    HF[Hugging Face dataset<br/>pinned commit] -->|scripts/download_data.py| RAW[data/raw/tickets.csv]
    RAW -->|data.load.load_tickets| DF[validated DataFrame, en only]
    DF -->|data.preprocess| PROC[data/processed/tickets.parquet<br/>text + split]
    PROC -->|model.train| M[models/queue.joblib<br/>models/priority.joblib]
    PROC -->|model.evaluate| R[reports/metrics.json<br/>confusion_*.png]
    M --> R
    PROC -->|train split| EMB[retrieval.embed]
    EMB -->|retrieval.index| Q[(Qdrant)]
    Q -->|test split queries| R
```

## Deployment (`docker compose up`)

| Service | Image | Port | Volumes |
|---|---|---|---|
| `qdrant` | `qdrant/qdrant:v1.20.0` | 6333 | `qdrant_data:/qdrant/storage` |
| `api` | built from `Dockerfile` | 8000 | `./models:/app/models:ro`, `fastembed_cache:/app/.cache` |
| `ui` | same image, different command | 8501 | none |

Training and indexing run on the host (`make train`, `make index`) against Qdrant on
`localhost:6333`. The API container reads `models/` through a read-only mount.

## Module boundaries

| Module | Responsibility | Depends on |
|---|---|---|
| `config.py` | Settings from env / `.env` (pydantic-settings) | none |
| `data/load.py` | Read the CSV, validate columns, filter rows | pandas |
| `data/preprocess.py` | `clean_text`, `build_text`, `split_data` | pandas, scikit-learn |
| `model/train.py` | Build and fit pipelines, save artifacts | scikit-learn, joblib |
| `model/evaluate.py` | Metrics dict, confusion PNG | scikit-learn, matplotlib |
| `model/predict.py` | `Predictor` | joblib |
| `retrieval/embed.py` | `Embedder` protocol, `FastEmbedEmbedder` | fastembed |
| `retrieval/index.py` | Ensure collection, upsert batches | qdrant-client |
| `retrieval/search.py` | `search_similar`, `precision_at_k` | qdrant-client |
| `api/*` | Schemas, app factory, routes, dependencies | fastapi |
| `ui/app.py` | Streamlit page that calls the API over HTTP | streamlit, httpx |

The API reaches the predictor, embedder and Qdrant client through FastAPI dependencies, so
`test_api.py` can override them with fakes.
