# Smart Support-Ticket Router Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a service that predicts the queue and priority of a support ticket and returns similar past tickets. It has an API, a Streamlit UI and real, reported metrics.

**Architecture:** Offline scripts download, clean and split the data, train two TF-IDF + LogisticRegression pipelines, and index the train-split embeddings into Qdrant. A FastAPI app loads the models, embeds incoming text with fastembed and queries Qdrant. Streamlit calls the API. Docker Compose runs qdrant, api and ui.

**Tech Stack:** Python 3.13, uv, scikit-learn 1.9, pandas 3.1, fastembed 0.9, qdrant-client 1.20, FastAPI 0.162, pydantic-settings 2.16, Streamlit 1.67, pytest 9.2, ruff 0.17, Docker, GitHub Actions.

**Spec:** `docs/SPEC.md` (architecture in `docs/ARCHITECTURE.md`, concepts in `docs/LEARNING.md`)

## Global Constraints

- Python `>=3.13,<3.14`. The Docker base image is `python:3.13-slim`.
- Dependencies are pinned in `pyproject.toml` (`==`) and locked in `uv.lock`.
- Dataset: `Tobi-Bueck/customer-support-tickets`, files `aa_dataset-tickets-multi-lang-5-2-50-version.csv` and `dataset-tickets-multi-lang-4-20k.csv`, revision `ddf1c81a5475992c4fa6752bf1e8b4e31f07bbeb`. Keep `language == "en"` only, with duplicate bodies removed (about 23.7k rows).
- Targets: `queue` (10 classes) and `priority` (`low`/`medium`/`high`). `random_state = 42`, `test_size = 0.2`, stratified by `queue`.
- Embeddings: fastembed `BAAI/bge-small-en-v1.5`, dim 384, cosine distance. The Qdrant collection is `tickets`, image `qdrant/qdrant:v1.20.0`.
- Tests never use the network, Docker or the real dataset, except tests marked `slow`, which are deselected by default.
- `.env`, `data/*`, `models/*` and `reports/*` are never committed (`.gitkeep` files are).
- Use the Qdrant `query_points` API (not the deprecated `search`). Check the qdrant-client, FastAPI and fastembed APIs in Context7 before coding.
- On this Windows machine, uv must use the signed python.org interpreter: `uv venv --python C:\Users\Omdev\AppData\Local\Python\pythoncore-3.13-64\python.exe`. Smart App Control blocks uv-managed Python.
- The README results table is filled only from `reports/metrics.json`.

## Git Workflow

- `git init` with default branch `main`. The first commit holds the docs and the scaffold. Then create `development` from `main`.
- One feature branch per milestone, cut from `development`: `feature/m0-scaffold`, `feature/m1-data`, `feature/m2-model`, `feature/m3-retrieval`, `feature/m4-api`, `feature/m5-ui-docker-ci`, `feature/m6-results`.
- Commit after each task (Conventional Commits, with the Claude co-author trailer).
- At the end of each milestone, when lint and tests are green: `git checkout development && git merge --no-ff feature/<m> && git push origin development feature/<m>`.
- After M6: merge `development` into `main` with `--no-ff`, tag `v0.1.0`, then push `main` and the tags.
- Never force-push. Never commit `.env`.

## Review Focus

1. **Ticket with an empty subject.** 2,607 English rows have one. `build_text("", body)` must not produce a leading newline artefact, and the route must accept a missing `subject`. Test: `test_build_text_empty_subject` (T1.2), `test_route_without_subject` (T4.2).
2. **Qdrant down or the collection missing at request time.** The route still returns predictions, with `similar_tickets == []` and one warning. Test: `test_route_qdrant_unavailable` (T4.2).
3. **API started before `make train`.** `/health` returns 200 with `models_loaded: false`, and the route returns 503 instead of crashing on startup. Test: `test_health_without_models`, `test_route_503_without_models` (T4.1, T4.2).
4. **Re-running `make index`.** No duplicate points. The count stays equal to the number of train rows. Test: `test_index_is_idempotent` (T3.2).
5. **Noisy input** (URLs, e-mails, extra whitespace, mixed case, non-ASCII). Cleaning is deterministic and keeps non-ASCII letters. Test: `test_clean_text_*` (T1.2).

---

## Milestone M0 — Scaffold (branch `feature/m0-scaffold`)

### Task 0.1: Project skeleton, tooling, config

**Files:** create `pyproject.toml`, `uv.lock`, `.gitignore`, `.env.example`, `Makefile`, `README.md` (skeleton), `src/ticket_router/__init__.py`, `src/ticket_router/config.py`, all package `__init__.py` files, `data/raw/.gitkeep`, `data/processed/.gitkeep`, `models/.gitkeep`, `reports/.gitkeep`, `tests/conftest.py`, `tests/fixtures/tickets_sample.csv`, `tests/test_config.py`.

**Interfaces — Produces:**
- `Settings(BaseSettings)` with fields: `raw_dir: Path = "data/raw"`, `processed_path: Path = "data/processed/tickets.pkl"`, `models_dir: Path = "models"`, `reports_dir: Path = "reports"`, `hf_repo_id`, `hf_filenames: list[str]`, `hf_revision` (values from Global Constraints), property `raw_paths -> list[Path]`, `language: str = "en"`, `sample_size: int | None = None`, `random_state: int = 42`, `test_size: float = 0.2`, `qdrant_url: str = "http://localhost:6333"`, `qdrant_api_key: SecretStr | None = None`, `collection_name: str = "tickets"`, `embedding_model: str = "BAAI/bge-small-en-v1.5"`, `embedding_dim: int = 384`, `api_url: str = "http://localhost:8000"`. Env prefix `TR_`, reads `.env`.
- `get_settings() -> Settings` (cached with `lru_cache`).
- Fixture `sample_df` (pytest): the 30-row hand-written CSV `tests/fixtures/tickets_sample.csv` with the raw columns. It has 3 queues (`Billing and Payments`, `Technical Support`, `Human Resources`) with 10 rows each, priorities mixed, 3 empty subjects, 2 German rows, and 1 row with an empty body. The rows are written by hand, not copied from the dataset.

**Steps:**
- [ ] Write `test_config.py`: `test_defaults` (collection `tickets`, dim 384) and `test_env_override` (`TR_COLLECTION_NAME=x` → `x`, using `monkeypatch`).
- [ ] Run `uv run pytest tests/test_config.py -v`. Expect FAIL (`ModuleNotFoundError`).
- [ ] Add `pyproject.toml` with hatchling, `src` layout, pinned deps and a dev group (`pytest`, `ruff`, `httpx`). Ruff rules `E,F,I,UP,B`, line length 100. Pytest options: `markers = ["slow"]`, `addopts = "-m 'not slow'"`. Then add `config.py`.
- [ ] Run `uv run pytest -v && uv run ruff check .`. Expect PASS.
- [ ] Commit: `chore: scaffold project, tooling and settings`.

**Definition of done:** `make setup`, `make lint` and `make test` succeed. **Learning note:** pydantic-settings, the src layout, pytest fixtures.

### Task 0.2: Download script

**Files:** create `scripts/download_data.py`, `tests/test_download.py`.

**Interfaces — Produces:** `download(settings: Settings, force: bool = False) -> list[Path]`, which calls `huggingface_hub.hf_hub_download(repo_id, filename, revision, repo_type="dataset")` for each name in `settings.hf_filenames` and copies each file into `settings.raw_dir`. Also a CLI flag `--force`. 
**Steps:**
- [ ] Write `test_download_skips_existing` (file exists, no `--force`, so `hf_hub_download` is not called; monkeypatched) and `test_download_force_calls_hub` (called with the pinned revision).
- [ ] Run them. Expect FAIL. Implement. Run them again. Expect PASS.
- [ ] Commit: `feat: add pinned dataset download script`. Merge M0 into `development` and push.

**Definition of done:** `make data` creates both CSVs in `data/raw/` (~26 MB and ~19 MB). **Learning note:** `huggingface_hub`, reproducible data via a pinned revision.

---

## Milestone M1 — Data (branch `feature/m1-data`)

### Task 1.1: Load and validate

**Files:** create `src/ticket_router/data/load.py`, `tests/test_load.py`.

**Interfaces — Produces:**
- `REQUIRED_COLUMNS = ("subject", "body", "answer", "queue", "priority", "type", "language")`
- `class DataValidationError(ValueError)`
- `load_tickets(paths: Sequence[Path], language: str = "en", sample_size: int | None = None, random_state: int = 42) -> pd.DataFrame`. It returns the columns `ticket_id, subject, body, answer, queue, priority, type`. `ticket_id` is the row index after concatenation, NaN is filled with `""` for subject and answer, rows with an empty body or label are dropped, and duplicates on `body.str.strip().str.lower()` are dropped with `keep="first"`. When `sample_size` is set, sampling is stratified by queue (`train_test_split(train_size=...)` or `groupby.sample`).

**Tests:** `test_load_filters_language` (the fixture gives 27 rows: 30 minus 2 German minus 1 empty body), `test_load_dedupes_across_files` (a second fixture CSV `tickets_sample_extra.csv` with 3 rows, 1 of which duplicates a body from the first file in different case, gives 29 rows), `test_load_missing_column_raises`, `test_ticket_id_is_stable`, `test_sample_size_keeps_all_queues`.

- [ ] Write the tests and run them. Expect FAIL. Implement. Run them again. Expect PASS. Commit: `feat(data): load and validate tickets`.

**Definition of done:** the tests pass, and `load_tickets` on the real files returns about 23.7k rows (the exact count is recorded in `models/metadata.json`). **Learning note:** pandas `read_csv`, boolean masks, `fillna`, schema validation.

### Task 1.2: Preprocess and split

**Files:** create `src/ticket_router/data/preprocess.py`, `scripts/prepare.py`, `tests/test_preprocess.py`.

**Interfaces — Produces:**
- `clean_text(text: str) -> str`: lowercase, URLs → `<url>`, e-mails → `<email>`, whitespace collapsed, stripped.
- `build_text(subject: str, body: str) -> str`: `clean_text(f"{subject}\n{body}")` when there is a subject, else `clean_text(body)`.
- `add_text_column(df) -> pd.DataFrame`
- `split_data(df, test_size: float, random_state: int) -> pd.DataFrame` adds `split` ∈ {`train`, `test`}, stratified by `queue`.
- `prepare(settings) -> pd.DataFrame` runs load, text and split, then writes `settings.processed_path` (pandas pickle).

**Tests:** `test_clean_text_replaces_url_and_email`, `test_clean_text_collapses_whitespace`, `test_clean_text_keeps_non_ascii` (`"Grüße Café"` → `"grüße café"`), `test_clean_text_is_idempotent`, `test_build_text_empty_subject` (equal to `clean_text(body)`), `test_split_is_stratified_and_deterministic` (every queue is present in both splits, and two calls give identical splits).

- [ ] Write the tests, see them FAIL, implement, see them PASS. Commit: `feat(data): text cleaning and stratified split`. Merge M1 and push.

**Definition of done:** `make prepare` writes the processed pickle with a ~80/20 split. **Learning note:** regex cleaning, why to stratify, data leakage.

---

## Milestone M2 — Model (branch `feature/m2-model`)

### Task 2.1: Train

**Files:** create `src/ticket_router/model/train.py`, `tests/test_train.py`.

**Interfaces — Produces:**
- `TARGETS = ("queue", "priority")`
- `build_pipeline(random_state: int = 42) -> Pipeline`: `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100_000)` followed by `LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)`.
- `train_models(df: pd.DataFrame, random_state: int = 42) -> dict[str, Pipeline]`, fit on `df[df.split == "train"]`.
- `save_models(models: dict[str, Pipeline], models_dir: Path, metadata: dict) -> None` writes `{target}.joblib` and `metadata.json`.

**Tests:** `test_pipeline_fits_and_predicts_known_labels`, `test_queue_macro_f1_sanity` (fixture, train on all 27 rows and score on the same rows, macro-F1 ≥ 0.8; this is only a sanity check that it learns), `test_save_models_writes_files` (`tmp_path`).

- [ ] Write the tests, see them FAIL, implement, see them PASS. Commit: `feat(model): tfidf + logistic regression pipelines`.

**Learning note:** `Pipeline`, `TfidfVectorizer`, `LogisticRegression`, `class_weight`.

### Task 2.2: Evaluate

**Files:** create `src/ticket_router/model/evaluate.py`, `tests/test_evaluate.py`.

**Interfaces — Produces:**
- `evaluate_model(model, texts: Sequence[str], y_true: Sequence[str]) -> dict` returns the keys `macro_f1`, `accuracy`, `per_class` (the classification_report dict), `labels`, `confusion` (a list of lists).
- `evaluate_baseline(train_texts, y_train, test_texts, y_test) -> dict`, with the same keys, using `DummyClassifier(strategy="most_frequent")`.
- `plot_confusion(confusion: list[list[int]], labels: list[str], path: Path) -> None` uses `ConfusionMatrixDisplay` with the Agg backend.
- `write_metrics(metrics: dict, path: Path) -> None` merges into an existing JSON file, so retrieval can add its own keys later.

**Tests:** `test_evaluate_keys_and_ranges` (0 ≤ macro_f1 ≤ 1, confusion shape = len(labels)²), `test_baseline_below_model_on_fixture`, `test_plot_confusion_writes_png`, `test_write_metrics_merges`.

- [ ] Write the tests, see them FAIL, implement, see them PASS. Commit: `feat(model): metrics, baseline, confusion matrix`.

**Learning note:** macro vs. weighted F1, reading a confusion matrix, why a baseline matters.

### Task 2.3: Predict and train CLI

**Files:** create `src/ticket_router/model/predict.py`, `scripts/train.py`, `tests/test_predict.py`.

**Interfaces — Produces:**
- `@dataclass(frozen=True) Prediction(label: str, confidence: float)`
- `class ModelsNotFoundError(FileNotFoundError)`
- `Predictor(models: dict[str, Pipeline])`, with `Predictor.from_dir(models_dir: Path) -> Predictor` (raises `ModelsNotFoundError`) and `predict(text: str) -> dict[str, Prediction]`. The input is cleaned with `clean_text`, and the confidence is the highest `predict_proba` value.
- `scripts/train.py`: `prepare` (if the processed pickle is missing), then `train_models`, `save_models`, evaluation on the test split for each target plus the baseline, `write_metrics` to `reports/metrics.json`, and the PNGs.

**Tests:** `test_predict_returns_both_targets`, `test_confidence_in_unit_interval`, `test_from_dir_missing_raises`, `test_predict_roundtrip_after_save` (`tmp_path`).

- [ ] Write the tests, see them FAIL, implement, see them PASS. Commit: `feat(model): predictor and train CLI`. Run `make train` on the real data and check that `reports/metrics.json` exists. Merge M2 and push.

**Learning note:** `predict_proba`, model persistence with joblib, how to read a calibrated-ish confidence.

---

## Milestone M3 — Retrieval (branch `feature/m3-retrieval`)

### Task 3.1: Embedder

**Files:** create `src/ticket_router/retrieval/embed.py`, `tests/fakes.py`, `tests/test_embed.py`.

**Interfaces — Produces:**
- `class Embedder(Protocol)` with `dim: int` and `embed(texts: Sequence[str]) -> list[list[float]]`.
- `FastEmbedEmbedder(model_name: str, dim: int, cache_dir: str | None = None)` wraps `fastembed.TextEmbedding`, loads lazily, and converts the numpy output to lists.
- `tests/fakes.py: HashingEmbedder(dim=384)` is deterministic: a bag-of-words hash built with `sklearn.feature_extraction.text.HashingVectorizer`, then L2-normalised. Similar words give similar vectors, so the retrieval tests are meaningful.

**Tests:** `test_fake_embedder_shape_and_determinism`. `test_fastembed_real_model` is marked `@pytest.mark.slow` (downloads the model, dim 384).

- [ ] Write the tests, see them FAIL, implement, see them PASS. Commit: `feat(retrieval): embedder interface and fastembed impl`.

**Learning note:** text embeddings, cosine similarity, dependency inversion for testability.

### Task 3.2: Index

**Files:** create `src/ticket_router/retrieval/index.py`, `scripts/index.py`, `tests/test_retrieval.py` (index part).

**Interfaces — Produces:**
- `ensure_collection(client: QdrantClient, name: str, dim: int) -> bool` (True if created), with `VectorParams(size=dim, distance=Distance.COSINE)`.
- `index_tickets(client, embedder: Embedder, df: pd.DataFrame, collection: str, batch_size: int = 256) -> int` upserts `PointStruct(id=ticket_id, vector, payload={subject, body, answer, queue, priority, type})` and returns the count.
- `scripts/index.py`: loads the processed pickle, keeps the train split, runs `ensure_collection` and then `index_tickets` with a progress print.
- A pytest fixture `qdrant` → `QdrantClient(":memory:")`.

**Tests:** `test_ensure_collection_creates_once`, `test_index_upserts_all_rows` (`client.count(...).count == len(df)`), `test_index_is_idempotent`, `test_payload_fields_present`.

- [ ] Write the tests, see them FAIL, implement, see them PASS. Commit: `feat(retrieval): qdrant collection and indexing`.

**Learning note:** Qdrant collections, points, payloads, batching, idempotent upserts.

### Task 3.3: Search and precision@k

**Files:** create `src/ticket_router/retrieval/search.py`. Modify `tests/test_retrieval.py` and `scripts/index.py` (append precision@5 to the metrics).

**Interfaces — Produces:**
- `@dataclass(frozen=True) SimilarHit(ticket_id: int, score: float, payload: dict)`
- `search_similar(client, embedder, text: str, collection: str, top_k: int = 5, queue: str | None = None) -> list[SimilarHit]` uses `client.query_points(..., query_filter=Filter(must=[FieldCondition(key="queue", match=MatchValue(value=queue))]))` when a queue is given.
- `precision_at_k(client, embedder, df_test: pd.DataFrame, collection: str, k: int = 5) -> float`.

**Tests:** `test_search_returns_top_k_sorted`, `test_search_finds_near_duplicate_first` (a query identical to an indexed row ranks it first), `test_search_queue_filter` (all hits have that queue), `test_precision_at_k_range_and_value` (fixture split gives a value in [0, 1] and ≥ 0.5 with the fake embedder).

- [ ] Write the tests, see them FAIL, implement, see them PASS. Commit: `feat(retrieval): filtered similarity search and precision@k`. Run `docker compose up -d qdrant && make index` on the real data. Merge M3 and push.

**Learning note:** `query_points`, payload filters, retrieval metrics.

---

## Milestone M4 — API (branch `feature/m4-api`)

### Task 4.1: Schemas, app factory, health

**Files:** create `src/ticket_router/api/schemas.py`, `src/ticket_router/api/deps.py`, `src/ticket_router/api/main.py`, `tests/test_api.py` (health part).

**Interfaces — Produces:**
- `schemas`: `TicketRequest`, `LabelPrediction`, `SimilarTicket`, `RouteResponse`, `HealthResponse`, with the exact fields and limits from SPEC §6.
- `deps`: `get_settings`, `get_predictor() -> Predictor | None`, `get_embedder() -> Embedder`, `get_qdrant() -> QdrantClient`. They are created once in the lifespan and stored on `app.state`. A missing model gives `None`, not a crash.
- `create_app(settings: Settings | None = None) -> FastAPI` and a module-level `app = create_app()`.

**Tests:** `test_health_ok` (fakes injected through `app.dependency_overrides` give `models_loaded` true and qdrant `ok`), `test_health_without_models` (200, `status` `degraded`), `test_request_validation` (empty body gives 422, `top_k=0` gives 422, `top_k=21` gives 422).

- [ ] Write the tests, see them FAIL, implement, see them PASS. Commit: `feat(api): app factory, schemas, health`.

**Learning note:** FastAPI lifespan, dependency injection, Pydantic validation.

### Task 4.2: Route

**Files:** create `src/ticket_router/api/routes.py`. Modify `tests/test_api.py`.

**Interfaces — Produces:** `POST /tickets/route` returns a `RouteResponse` as described in SPEC §6.

**Tests:** `test_route_happy_path` (fake predictor + fake embedder + in-memory Qdrant indexed with the fixture; response shape and `len(similar_tickets) == top_k`), `test_route_without_subject`, `test_route_filter_by_queue`, `test_route_qdrant_unavailable` (the client raises, so the result is `[]` plus one warning), `test_route_503_without_models`, `test_body_preview_truncated_to_200`.

- [ ] Write the tests, see them FAIL, implement, see them PASS. Commit: `feat(api): ticket routing endpoint`. Merge M4 and push.

**Learning note:** `TestClient`, `dependency_overrides`, graceful degradation.

---

## Milestone M5 — UI, Docker, CI (branch `feature/m5-ui-docker-ci`)

### Task 5.1: Streamlit UI

**Files:** create `ui/app.py`, `tests/test_ui.py`.

**Interfaces — Produces:** `call_api(api_url: str, payload: dict, client: httpx.Client | None = None) -> dict` is kept outside the Streamlit calls so it can be tested. The page layout follows SPEC FR-13.

**Tests:** `test_call_api_posts_payload` (uses `httpx.MockTransport`), `test_call_api_raises_on_503`, and a smoke test with `streamlit.testing.v1.AppTest.from_file("ui/app.py").run()` that checks for no exception.

- [ ] Write the tests, see them FAIL, implement, see them PASS. Commit: `feat(ui): streamlit demo page`.

### Task 5.2: Docker and CI

**Files:** create `Dockerfile` (multi-stage, uv, non-root user), `docker-compose.yml`, `.dockerignore`, `.github/workflows/ci.yml`.

- [ ] Compose services follow ARCHITECTURE.md. `api` has a healthcheck on `/health` and depends on `qdrant`. `ui` sets `TR_API_URL=http://api:8000`.
- [ ] CI: on push and PR, run `ubuntu-latest`, `astral-sh/setup-uv`, `uv sync --locked`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`.
- [ ] Verify: `docker compose up -d --build`, then `curl localhost:8000/health` returns 200, and `localhost:8501` loads. Commit: `chore: docker compose and ci`. Merge M5 and push, then check that CI is green on GitHub.

**Learning note:** multi-stage images, compose networking, CI caching.

---

## Milestone M6 — Results and portfolio (branch `feature/m6-results`)

### Task 6.1: Real run, results and docs

**Files:** create `scripts/bench.py`, `docs/RESUME_BULLETS.md`, `docs/LINKEDIN_POST.md`. Modify `README.md`.

- [ ] `make data prepare train index` on the full English set, then `python scripts/bench.py` (200 requests, p50/p95).
- [ ] Fill the README results table from `reports/metrics.json`: model vs. baseline macro-F1 for each target, precision@5, and p95. Embed the confusion PNG (generated locally, then copied to `docs/img/` and committed on purpose). Add the dataset attribution and the CC BY-NC 4.0 note.
- [ ] Write RESUME_BULLETS.md and LINKEDIN_POST.md with `[metric]` placeholders. Fill a placeholder only with numbers from `metrics.json`, each with a source note.
- [ ] Commit: `docs: results and portfolio templates`. Merge into `development`, then `development` into `main`. Tag `v0.1.0` and push.

**Definition of done:** a fresh clone can run `make setup data train index up` and get a working UI. The README numbers match `metrics.json`.

---

## Running one task's tests

Each test docstring starts with its task ID (e.g. `"""T1.2: ..."""`). To run only that task's tests:

```bash
uv run pytest tests/test_preprocess.py -v          # by file
uv run pytest -k "clean_text" -v                    # by name
uv run pytest -m slow                               # the real-model tests
```

## Make targets

`setup` (uv sync), `lint`, `format`, `test`, `data`, `prepare`, `train`, `index`, `run` (uvicorn), `ui` (streamlit), `up`, `down`. Make is not installed on this machine yet. Install it with `winget install ezwinports.make`, or run the `uv run …` command shown in each target.
