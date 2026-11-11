# Handoff — Smart Support-Ticket Router

The project's owner's manual. Read it top to bottom once. After that, use §8, "How to change
things", as a recipe book. Status is as of 2026-11-11.

---

## 1. What this is and why

**What:** a service that takes a customer-support ticket (subject + body) and returns:

1. **queue**: which team should handle it (10 classes, e.g. *Billing and Payments*), with a
   confidence score;
2. **priority**: `low` / `medium` / `high`, with a confidence score;
3. **similar past tickets**: the top-k most similar old tickets, including how they were
   answered.

**Why it exists:** it is a learning and portfolio project. It shows classic ML
(scikit-learn), vector search (Qdrant + embeddings), an API (FastAPI), a UI (Streamlit), and
engineering practice (tests, Docker, CI) in one small, honest, reproducible repo.

**Why these choices:**

| Choice | Reason |
|---|---|
| TF-IDF + LogisticRegression | Fast (trains in about 20 s), explainable, a strong baseline for text. `predict_proba` gives the confidence. |
| Two separate models (queue, priority) | Separate problems. Each can be tuned or replaced on its own. |
| fastembed `BAAI/bge-small-en-v1.5` | Small (384 dims), runs on CPU through ONNX, no PyTorch, small Docker image. |
| Qdrant | A real vector database with payload filters (for example, "only tickets from queue X"). |
| Index only the **train** split | So the precision@5 measured on the test split is honest: no test ticket can find itself. |
| Macro-F1 as the headline metric | The queues are very imbalanced (6,836 vs. 341 tickets). Accuracy would hide bad small classes. |
| Pickle (not parquet) for processed data | Windows Smart App Control blocks the `pyarrow` DLL on this laptop (see §9). |

---

## 2. Current status

| Milestone | State |
|---|---|
| M0 Scaffold (config, tooling, download) | ✅ merged to `development` |
| M1 Data (load, dedupe, clean, split) | ✅ merged |
| M2 Model (train, evaluate, predict) | ✅ merged |
| M3 Retrieval (embed, index, search, precision@k) | ✅ merged |
| M4 API (health, route) | ✅ merged |
| M5 UI + Docker + CI | ✅ merged. The stack was verified locally: `/health` returned 200 and the UI returned 200. |
| Final code review fixes (I1–I4) | ✅ committed on `feature/m6-results` |
| M6 Results (full index, benchmark, README numbers, release) | ⏳ in progress |

**First real results** (test split, 4,731 tickets):
- Queue macro-F1 **0.532** vs. baseline 0.045
- Priority macro-F1 **0.612** vs. baseline 0.195
- Precision@5 and latency are not measured yet.

**Why queue F1 is "only" 0.53:** the confusion matrix (`reports/confusion_queue.png`) shows
*Technical Support*, *IT Support*, *Product Support* and *Customer Service* overlapping
heavily. The data is synthetic and these queues use the same vocabulary. Small, distinct
queues (Billing, HR, Service Outages) score much better.

**Remaining steps:**
1. Finish indexing, which writes `retrieval.precision_at_5` into `reports/metrics.json`.
2. `python scripts/train.py` again, so the metadata records the prepare parameters.
3. Start the stack and run `python scripts/bench.py`, which writes the latency.
4. Fill the README results table and copy the confusion PNG to `docs/img/`.
5. Merge `feature/m6-results` into `development`, then `development` into `main`. Tag `v0.1.0`
   and push.

---

## 3. The big picture

There are two separate flows.

### Offline (run by you, on the host)

```
HuggingFace CSVs ──download_data.py──> data/raw/*.csv
data/raw ──prepare.py──> data/processed/tickets.pkl   (clean text + train/test split)
tickets.pkl ──train.py──> models/queue.joblib, models/priority.joblib, models/metadata.json
                        └> reports/metrics.json, reports/confusion_*.png
tickets.pkl (train rows) ──index.py──> Qdrant collection "tickets"
tickets.pkl (test rows)  ──index.py──> reports/metrics.json["retrieval"]
```

### Online (one request)

```
Streamlit UI ──HTTP──> FastAPI POST /tickets/route
   1. validate request (schemas.py)
   2. text = build_text(subject, body)              ← the SAME function used in training
   3. Predictor.predict(text) → queue + priority    (two sklearn pipelines)
   4. embedder.embed(text) → 384 floats             (fastembed)
   5. Qdrant query_points(top_k, optional queue filter)
   6. map hits → SimilarTicket, return JSON
   If step 4/5 fails → predictions still returned, similar_tickets = [], one warning.
```

**The single most important rule:** training, indexing and serving all build their text with
`build_text()` / `clean_text()` in `src/ticket_router/data/preprocess.py`. If you change
cleaning, you **must** re-run `prepare → train → index`. Otherwise the model sees text at
request time that is different from what it learned on (train/serve skew).

---

## 4. Repository map

```
ticket-router/
├── src/ticket_router/          ← the installable package (all real logic)
│   ├── config.py               settings (env vars TR_*), single source of paths/params
│   ├── client.py               HTTP client used by the UI and bench
│   ├── data/load.py            read CSVs, validate columns, filter English, dedupe
│   ├── data/preprocess.py      clean_text, build_text, split_data, prepare, load_or_prepare
│   ├── model/train.py          build_pipeline (TF-IDF+LogReg), train_models, save_models
│   ├── model/evaluate.py       metrics dict, baseline, confusion PNG, write_metrics (merge)
│   ├── model/predict.py        Predictor (loads joblib files, returns label+confidence)
│   ├── retrieval/embed.py      Embedder protocol + FastEmbedEmbedder
│   ├── retrieval/index.py      ensure_collection, index_tickets
│   ├── retrieval/search.py     search_similar, precision_at_k
│   └── api/
│       ├── main.py             create_app + lifespan (loads models, embedder, qdrant once)
│       ├── deps.py             FastAPI dependencies (tests override these)
│       ├── routes.py           GET /health, POST /tickets/route
│       └── schemas.py          request/response models (the API contract)
├── scripts/                    thin CLIs that call the package
│   ├── download_data.py  prepare.py  train.py  index.py  bench.py
├── ui/app.py                   Streamlit page
├── tests/                      pytest; fixtures/ = 33 hand-written tickets; fakes.py = test doubles
├── notebooks/01_eda.ipynb      exploration questions + starter cells
├── docs/                       SPEC, ARCHITECTURE, PLAN, LEARNING, this file, portfolio templates
├── data/ models/ reports/      generated, gitignored (only .gitkeep committed)
├── Dockerfile                  multi-stage uv build; one image runs API (default) or UI
├── docker-compose.yml          qdrant + api + ui
├── .github/workflows/ci.yml    ruff + pytest + docker build on every push
├── Makefile                    shortcuts (needs GNU make; see §9)
└── pyproject.toml / uv.lock    pinned dependencies
```

---

## 5. Each stage in detail

### 5.1 Data — `data/load.py`, `data/preprocess.py`

- **Source:** two CSVs from `Tobi-Bueck/customer-support-tickets`, pinned to commit
  `ddf1c81…` (in `config.py`), so the data can never silently change.
- **`load_tickets(paths)`:**
  - Concatenates the files (the main file first).
  - Adds a `ticket_id` (the row position, which is stable).
  - Keeps `language == "en"` and drops rows with an empty body or label.
  - **Removes duplicate bodies** (case-insensitive, first wins), because about 4.6k tickets
    appear in both files.
  - Result: **23,654** tickets.
- **`clean_text`:** e-mail addresses become `<email>`, URLs become `<url>`, whitespace is
  collapsed, and text is lowercased. Applying it twice gives the same result.
- **`build_text(subject, body)`:** `subject + "\n" + body`, cleaned. With an empty subject it
  is the body alone.
- **`split_data`:** 80/20, **stratified by queue**, `random_state=42`.
- **`prepare()`:** runs all of the above, writes `tickets.pkl`, and stores its parameters in
  `df.attrs["prepare"]`. **`load_or_prepare()`** reuses the pickle only when those parameters
  match the current settings, so the numbers can never describe a different dataset.

### 5.2 Model — `model/*.py`

- **Pipeline:** `TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True, max_features=100_000)`
  followed by `LogisticRegression(max_iter=2000, class_weight="balanced")`.
  - `class_weight="balanced"` makes mistakes on small classes cost more, which raises macro-F1.
- **Training:** fits only on `split == "train"` rows. A test checks this, using a "LEAK" label.
- **Evaluation:** macro-F1, accuracy, per-class report and confusion matrix on the test
  split. The same metrics are computed for a `DummyClassifier(most_frequent)` baseline.
- **Prediction:** `Predictor.from_dir("models")`. The confidence is the highest
  `predict_proba` value. It is *not* a calibrated probability; treat 0.75 as "fairly sure",
  not "75% correct".

### 5.3 Retrieval — `retrieval/*.py`

- **Embedder:** `FastEmbedEmbedder` downloads the model on first use (about 130 MB) to
  `TR_EMBEDDING_CACHE_DIR`. Its embed batch size is 16; smaller batches mean less padding,
  which measured about 1.7× faster on this laptop.
- **Index:** `ensure_collection(recreate=True)` drops the old collection first, so stale
  points from an earlier split can't leak into test results. It also rebuilds when the vector
  size changes.
  - Points: `id = ticket_id`, `vector = embedding`.
  - Payload: `subject, body, answer, queue, priority, type`.
- **Search:** `client.query_points(...)`, with an optional `Filter(queue == X)`.
- **Precision@5:** for each test ticket, the fraction of its top-5 neighbours that have the
  same queue, averaged over all test tickets.
- **Speed:** about 10 docs/s on this laptop's CPU. Indexing 18.9k train tickets takes about
  30–45 minutes, and the precision run adds about 8 minutes.

### 5.4 API — `api/*.py`

- **The lifespan (startup) creates three objects once and keeps them on `app.state`:**
  - the Predictor, which is `None` if the models are missing or corrupt, and the app still
    starts;
  - the embedder, which gets a warm-up call;
  - the Qdrant client.
- **`GET /health`:** always returns 200.
  - `status` is `ok` or `degraded`.
  - `qdrant` is `ok`, `unavailable` or `missing_collection`.
- **`POST /tickets/route`:**
  - Returns 422 for invalid input (empty body, `top_k` outside 1–20, subject over 300 chars,
    body over 10k).
  - Returns 503 when no models are loaded.
  - Otherwise returns 200, plus a warning if the search failed.
- **Swagger:** http://localhost:8000/docs

### 5.5 UI — `ui/app.py`

- The sidebar shows API health.
- The page has example tickets, a form, a `top_k` slider, a "filter by predicted queue"
  checkbox, two metrics with confidence bars, and the similar tickets as expandable cards.
- It talks to the API only through `ticket_router.client` and has no ML code itself.

### 5.6 Docker — `Dockerfile`, `docker-compose.yml`

- **One image runs both API and UI.** The default command is uvicorn; compose overrides it
  for the `ui` service.
- It runs as non-root user `app`. The image is about 330 MB.
- **`api`:**
  - mounts `./models` read-only, so **training happens on the host and the container picks it
    up on restart**;
  - keeps the fastembed cache in a named volume, so the model is downloaded only once;
  - has a healthcheck with a 120 s start period.
- **`ui`:** waits until `api` is healthy.
- **`qdrant`:** data is persisted in the `qdrant_data` volume.

### 5.7 Tests and CI

- **70 offline tests, plus 1 slow test.** The offline tests never need the internet, Docker or the real data.
  - Fixtures: 33 hand-written tickets.
  - `tests/fakes.py`: `HashingEmbedder` (a deterministic fake embedder) and `FakePredictor`.
  - Qdrant runs as `QdrantClient(":memory:")`.
  - API tests swap the dependencies through `app.dependency_overrides`.
- The test marked `@pytest.mark.slow` downloads the real model. Run it with
  `pytest -m slow`.
- Every test docstring starts with its plan task ID (e.g. `T3.2`), which maps to `docs/PLAN.md`.
- **CI** (`.github/workflows/ci.yml`): on every push it runs `uv sync --locked`, ruff lint and
  format check, pytest, and then a Docker build.

---

## 6. Day-to-day commands

On Windows, without make, use the right column (see §9).

| Task | make | Without make |
|---|---|---|
| Install | `make setup` | `uv sync` |
| Lint | `make lint` | `.venv/Scripts/python.exe -m ruff check .` |
| Format | `make format` | `.venv/Scripts/python.exe -m ruff format .` |
| Tests | `make test` | `.venv/Scripts/python.exe -m pytest` |
| One task's tests | – | `.venv/Scripts/python.exe -m pytest -k "T3.2 or retrieval"` |
| Download data | `make data` | `.venv/Scripts/python.exe scripts/download_data.py` |
| Clean + split | `make prepare` | `.venv/Scripts/python.exe scripts/prepare.py` |
| Train + evaluate | `make train` | `.venv/Scripts/python.exe scripts/train.py` |
| Start Qdrant | – | `docker compose up -d qdrant` |
| Index + precision@5 | `make index` | `.venv/Scripts/python.exe scripts/index.py` |
| API locally | `make run` | `.venv/Scripts/python.exe -m uvicorn ticket_router.api.main:app --reload` |
| UI locally | `make ui` | `.venv/Scripts/python.exe -m streamlit run ui/app.py` |
| Whole stack | `make up` | `docker compose up -d --build` |
| Benchmark | `make bench` | `.venv/Scripts/python.exe scripts/bench.py` |

**Full rebuild from scratch:** download, then prepare, then train, then start Qdrant, then
index, then `docker compose up -d --build`. After retraining only, run
`docker compose restart api`, which reloads the models.

---

## 7. Configuration (`src/ticket_router/config.py`)

Every setting can be overridden with an env var prefixed `TR_` or in a `.env` file (copy
`.env.example`). Never commit `.env`.

| Env var | Default | Effect |
|---|---|---|
| `TR_SAMPLE_SIZE` | unset (all rows) | Develop on a stratified subset, e.g. `3000`. Re-run prepare/train/index. |
| `TR_TEST_SIZE` | `0.2` | Test fraction. |
| `TR_RANDOM_STATE` | `42` | Seed for the split and the model. |
| `TR_LANGUAGE` | `en` | Language filter. |
| `TR_QDRANT_URL` | `http://localhost:6333` | Qdrant address. Compose sets `http://qdrant:6333` for the API container. |
| `TR_QDRANT_API_KEY` | unset | Only for Qdrant Cloud. |
| `TR_COLLECTION_NAME` | `tickets` | Qdrant collection. |
| `TR_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed model name. |
| `TR_EMBEDDING_DIM` | `384` | **Must match the model.** |
| `TR_EMBEDDING_CACHE_DIR` | unset | Where the model files are cached. |
| `TR_API_URL` | `http://localhost:8000` | Where the UI sends requests. |
| `TR_MODELS_DIR`, `TR_REPORTS_DIR`, `TR_PROCESSED_PATH`, `TR_RAW_DIR` | see file | Paths. |

---

## 8. How to change things (recipes)

For each change: edit the code, add or adjust a test, run the tests, re-run the stages that
are affected, then commit on a feature branch.

**"Which stages do I re-run?"**

| You changed… | Re-run |
|---|---|
| cleaning / `build_text` / dedupe / split / sample size | prepare → train → index → restart api |
| only the classifier (pipeline params, model type) | train → restart api |
| only the embedding model | index → restart api |
| only API / UI code | `docker compose up -d --build` |

**Recipes:**

- **Try a different classifier** (e.g. `LinearSVC`, `ComplementNB`):
  - Edit `build_pipeline()` in `model/train.py`.
  - The model needs `predict_proba` for the confidence. For `LinearSVC`, wrap it in
    `CalibratedClassifierCV`.
  - Compare `reports/metrics.json` before and after.
- **Tune TF-IDF:** edit the `TfidfVectorizer(...)` arguments in the same function. Try, for
  example, `ngram_range=(1,3)`, character n-grams with `analyzer="char_wb"`, or `min_df=3`.
- **Use different settings for queue and priority:** change `train_models()` to call two
  builders, `build_pipeline(target)`.
- **Add a new prediction target** (e.g. `type`):
  1. Add `"type"` to `TARGETS` in `model/train.py`. The model file becomes `models/type.joblib`.
  2. Add `type: LabelPrediction` to `RouteResponse` in `api/schemas.py` and fill it in `routes.py`.
  3. Show it in `ui/app.py`.
  4. Update the tests and `FakePredictor` in `tests/fakes.py`.
- **Change the cleaning rules:** edit `clean_text()` in `data/preprocess.py`. Keep it
  idempotent (a test checks that). Then re-run prepare, train and index.
- **Change the embedding model:**
  1. Set `TR_EMBEDDING_MODEL` and **`TR_EMBEDDING_DIM`** (check the model card).
  2. Re-index. The collection is rebuilt automatically when the size changes.
- **Add a new search filter** (e.g. by priority):
  1. Add a parameter in `search.py` (`_queue_filter`, then generalise it).
  2. Add a request field in `schemas.TicketRequest`.
  3. Pass it in `routes.route_ticket`.
  4. Add a UI control.
  5. The payload already contains `priority`.
- **Change the API contract:** edit `api/schemas.py`. Update `docs/SPEC.md` §6, `tests/test_api.py` and `ui/app.py`.
- **Use Qdrant Cloud instead of Docker:** set `TR_QDRANT_URL` and `TR_QDRANT_API_KEY` in
  `.env`. No code change is needed.
- **Add German:** set `TR_LANGUAGE=de`. You will want a multilingual embedding model (and
  matching dim) and TF-IDF without English assumptions.
- **Add a dependency:** `uv add <pkg>==<version>`, which updates `pyproject.toml` and
  `uv.lock`. CI uses `--locked`, so always commit both.

---

## 9. Gotchas on this Windows laptop

1. **Smart App Control blocks unsigned executables and DLLs.**
   - The venv `.exe` launchers are blocked. Run tools as `.venv/Scripts/python.exe -m pytest`,
     `-m ruff`, `-m uvicorn`, `-m streamlit`. Never use `pytest.exe` directly.
   - `pyarrow` can't load, which is why the processed data is a pickle and not parquet.
   - The venv was created from the signed python.org interpreter:
     `uv venv --python C:/Users/Omdev/AppData/Local/Python/pythoncore-3.13-64/python.exe`.
     Don't let uv download its own Python.
2. **The first test run after big imports can end with "error during collection" and no
   message.** The cold DLL scan takes 15–70 s. Just re-run. This doesn't happen in CI (Linux).
3. **GNU make is not installed.** Install it with `winget install ezwinports.make`, or use the
   commands in §6.
4. **Docker Desktop must be running** before `docker compose`.
5. **Indexing is slow on CPU** (about 10 docs/s). Use `TR_SAMPLE_SIZE` while experimenting.
6. **Line endings:** `.gitattributes` forces LF. The "CRLF will be replaced" warnings are harmless.

---

## 10. Git workflow

- `main`: releases only (tagged, e.g. `v0.1.0`).
- `development`: finished milestones go here.
- `feature/<name>`: one per piece of work, branched from `development` and merged back with
  `git merge --no-ff`.
- Commit messages follow Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`).
- Remote: `origin` = GitHub `Omdevsinh007/ticket-router` (private). Check CI results in the
  repo's **Actions** tab.

---

## 11. Known limitations and deferred items

**Limitations:**
- The data appears **synthetic** (CC BY-NC 4.0, non-commercial). Real-world accuracy is
  unknown.
- The confidence scores are not calibrated.
- Queue overlap caps macro-F1. The ideas below might help, but nothing is promised.

**Minor review findings that were deliberately deferred:**
- M1: the `/health` Qdrant probe uses a 10 s client timeout, while the compose healthcheck
  allows 5 s.
- M2: `bench.py --n` larger than the test set raises an error.
- M3: a Makefile comment still says "parquet". `pyarrow` stays a dependency because Streamlit
  needs it.
- M4: deduplication uses `body.lower()`, not the fully cleaned text.
- M5: `client.py` creates an `httpx.Client` per call and never closes it.
- M6: the UI's Swagger link is hard-coded to `localhost:8000`.
- M7: SPEC NFR-6 says only `reports/*.png` is gitignored, but all of `reports/*` is.

**Improvement ideas:**
- Combine embeddings with TF-IDF features.
- Use a kNN vote from Qdrant as a second opinion.
- Run hyperparameter search with `GridSearchCV`.
- Calibrate the confidence scores.
- Merge the overlapping queues into one, if the business allows it.
- Cache the embeddings to disk so re-indexing is fast.

---

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `/health` → `models_loaded: false` | Run `train.py`, then `docker compose restart api`. |
| `/health` → `qdrant: missing_collection` | Run `index.py` (with Qdrant up). |
| `/health` → `qdrant: unavailable` | Qdrant isn't running: `docker compose up -d qdrant`. |
| Route returns `similar_tickets: []` + warning | Same as the two rows above. Predictions still work. |
| `An Application Control policy has blocked this file` | Use `.venv/Scripts/python.exe -m <tool>` (§9). |
| UI says "API not reachable" | The API container isn't healthy yet. On first start it downloads the model; wait about 1–2 min. |
| CI fails on `uv sync --locked` | `pyproject.toml` changed without `uv.lock`. Run `uv lock` and commit. |
