# Smart Support-Ticket Router — Specification

Status: draft for approval · Date: 2026-11-11

## 1. Problem statement

Support teams receive free-text tickets that must be sent to the right queue and given a
priority before anyone can work on them. Manual triage is slow and inconsistent. The router
reads a ticket's subject and body and returns:

1. the most likely **queue** (category) with a confidence score,
2. the most likely **priority** with a confidence score,
3. the **top-k most similar past tickets**, including how they were answered, so an agent has
   a head start.

The project is a portfolio piece. It must be honest, reproducible, and easy to run with one
command.

## 2. Users

| User | Need |
|---|---|
| Support agent | Paste a ticket in the Streamlit UI and see queue, priority and similar answered tickets. |
| Integrating service | Call `POST /tickets/route` and receive JSON. |
| Recruiter / reviewer | Read the README, see real metrics, run `docker compose up`. |

## 3. Data

Source: [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets),
files `aa_dataset-tickets-multi-lang-5-2-50-version.csv` (the main file) and
`dataset-tickets-multi-lang-4-20k.csv` (the 20k file), pinned to dataset commit
`ddf1c81a5475992c4fa6752bf1e8b4e31f07bbeb`. License CC BY-NC 4.0 (non-commercial; attribute
the author in the README). The data appears to be synthetic.

Measured on 2026-11-11:
- The main file has 28,587 rows, 16,338 of them with `language == "en"`. Of those English rows,
  2,607 have an empty subject and none have an empty body. The median body is 377 characters.
- The 20k file has 20,000 rows, 11,923 of them English. 4,595 of those English rows have a body
  that also appears in the main file.

The two files are concatenated, with the main file first. Duplicates are then removed on the
normalised `body` (strip + lowercase), keeping the first occurrence. This gives **about
23.7k unique English tickets**. Deduplication happens before the split, so the same ticket
cannot appear in both train and test.

### 3.1 Raw columns used

| Column | Type | Use |
|---|---|---|
| `subject` | str, may be empty | input text |
| `body` | str, required | input text |
| `answer` | str | payload shown with similar tickets |
| `queue` | str, 10 classes | target 1 (category) |
| `priority` | str, `low` / `medium` / `high` | target 2 |
| `type` | str: Incident / Request / Problem / Change | payload only |
| `language` | str | filter to `en` |

Columns `version` and `tag_1`…`tag_8` are ignored.

English queue counts in the main file: Technical Support 4737, Product Support 3073, Customer Service 2410,
IT Support 1942, Billing and Payments 1595, Returns and Exchanges 820, Service Outages and
Maintenance 664, Sales and Pre-Sales 513, Human Resources 348, General Inquiry 236. The
classes are imbalanced, so **macro-F1** is the headline metric.

English priority counts: medium 6618, high 6346, low 3374.

### 3.2 Processed schema (`data/processed/tickets.pkl`)

| Column | Type | Rule |
|---|---|---|
| `ticket_id` | int | stable row index after concatenation (main file rows first), used as the Qdrant point id |
| `subject` | str | stripped, `""` if missing |
| `body` | str | stripped, non-empty |
| `answer` | str | stripped, `""` if missing |
| `text` | str | `clean_text(subject + "\n" + body)` |
| `queue` | str | one of the 10 classes |
| `priority` | str | one of `low`, `medium`, `high` |
| `type` | str | as in raw |
| `split` | str | `train` or `test` |

The split is stratified by `queue`, with `test_size = 0.2` and `random_state = 42`.

## 4. Functional requirements

- **FR-1 Download.** `scripts/download_data.py` downloads both pinned CSVs into `data/raw/`.
  It is idempotent: existing files are skipped unless `--force` is passed.
- **FR-2 Load and validate.** Loading fails with a clear error when a required column is
  missing. It concatenates the files, keeps only English rows, drops rows with an empty body
  or a missing label, and removes duplicate bodies.
- **FR-3 Preprocess.** Text cleaning normalises whitespace, lowercases text, and replaces
  URLs and e-mail addresses with the tokens `<url>` and `<email>`. The output is deterministic.
- **FR-4 Train.** Two scikit-learn `Pipeline`s (TF-IDF + LogisticRegression) are trained, one
  for queue and one for priority. They are saved with joblib to `models/queue.joblib` and
  `models/priority.joblib`, together with `models/metadata.json` (training time, row counts,
  library versions, dataset commit).
- **FR-5 Baseline.** A `DummyClassifier(strategy="most_frequent")` is evaluated on the same
  split, so the results table shows real lift over the baseline.
- **FR-6 Evaluate.** Writes `reports/metrics.json` and the confusion matrix images
  `reports/confusion_queue.png` and `reports/confusion_priority.png`.
- **FR-7 Predict.** `Predictor` loads both models once and returns a label and confidence
  (the highest `predict_proba` value) for each target.
- **FR-8 Embed.** Text is converted to 384-dim vectors with fastembed `BAAI/bge-small-en-v1.5`.
  The embedder sits behind a small interface so tests can use a fake one.
- **FR-9 Index.** Creates the Qdrant collection `tickets` (cosine distance, size 384) if it is
  missing, then upserts **train-split** tickets in batches with payload
  `{subject, body, answer, queue, priority, type}`. Re-running the index is idempotent because
  point ids are `ticket_id`.
- **FR-10 Search.** Returns the top-k similar tickets for a text. It accepts an optional queue
  payload filter.
- **FR-11 Retrieval evaluation.** Computes precision@5 on the test split: for each test
  ticket, the fraction of the top-5 retrieved train tickets that share its queue, averaged
  over all test tickets. Written to `reports/metrics.json`.
- **FR-12 API.** FastAPI exposes `GET /health` and `POST /tickets/route` (contract in §6).
  Swagger is at `/docs`.
- **FR-13 UI.** A Streamlit page with subject and body inputs, a `top_k` slider and a
  "filter similar tickets by predicted queue" checkbox. It calls the API and shows both
  predictions with confidence bars, plus the similar tickets as expandable cards.
- **FR-14 One-command run.** `docker compose up` starts `qdrant`, `api` and `ui`.

## 5. Non-functional requirements

- **NFR-1 Reproducibility.** Fixed seeds, a pinned dataset commit, and pinned dependency
  versions in `uv.lock`.
- **NFR-2 Tests offline.** `pytest` needs no network, no Docker and no real dataset. It uses
  a fixture CSV, a fake embedder and `QdrantClient(":memory:")`. One optional test marked
  `slow` uses the real fastembed model.
- **NFR-3 Latency (target).** `POST /tickets/route` p95 under 300 ms on a local CPU after
  warm-up, with top_k = 5. Measured and reported, not enforced in CI.
- **NFR-4 Degradation.** If Qdrant is unreachable, the route still returns predictions with
  `similar_tickets: []` and a warning. If the models are missing, the route returns 503 and
  `/health` reports `models_loaded: false`.
- **NFR-5 Quality gates.** `ruff check .`, `ruff format --check .` and `pytest` pass in CI on
  every push.
- **NFR-6 No secrets in git.** The repository commits `.env.example`, never `.env`.
  `data/`, `models/` and `reports/*.png` contents are gitignored, except `.gitkeep` files.
- **NFR-7 Honest metrics.** README numbers come only from `reports/metrics.json` produced by a
  real run.

## 6. API contract

### `GET /health` → 200

```json
{ "status": "ok", "models_loaded": true, "qdrant": "ok", "version": "0.1.0" }
```

`qdrant` is `"ok"`, `"unavailable"` (not reachable) or `"missing_collection"` (run `make index`).
`status` is `"degraded"` when the models are missing or `qdrant` is not `"ok"`. The endpoint
returns 200 in every case, so container health checks only test liveness.

### `POST /tickets/route`

Request:

```json
{
  "subject": "Charged twice this month",
  "body": "I was charged twice for my subscription in November, please refund the duplicate.",
  "top_k": 5,
  "filter_by_queue": false
}
```

| Field | Rule |
|---|---|
| `subject` | optional, max 300 chars, default `""` |
| `body` | required, 1–10,000 chars after stripping |
| `top_k` | int 1–20, default 5 |
| `filter_by_queue` | bool, default false; when true, similar tickets come only from the predicted queue |

Response 200:

```json
{
  "queue": { "label": "Billing and Payments", "confidence": 0.91 },
  "priority": { "label": "medium", "confidence": 0.64 },
  "similar_tickets": [
    {
      "ticket_id": 10423,
      "score": 0.87,
      "subject": "Double charge on invoice",
      "body_preview": "Hello, my card was charged two times for...",
      "answer": "We have refunded the duplicate payment...",
      "queue": "Billing and Payments",
      "priority": "medium"
    }
  ],
  "warnings": []
}
```

`body_preview` holds the first 200 characters of the body.

Errors:
- 422: validation error (FastAPI default body), e.g. an empty body or `top_k` out of range.
- 503: `{"detail": "Models not loaded. Run `make train`."}`

## 7. Metrics to report

| Metric | Where |
|---|---|
| Macro-F1 (queue, priority) for both the model and the baseline | `reports/metrics.json` → README table |
| Per-class precision/recall/F1 | `classification_report(output_dict=True)` in `metrics.json` |
| Confusion matrix (queue, priority) | PNG files in `reports/` |
| Accuracy | `metrics.json` (secondary) |
| Retrieval precision@5 (same queue) | `metrics.json` |
| API p95 latency | measured by `scripts/bench.py` and added to the README by hand |

## 8. Out of scope

Multilingual (German) support, LLM-generated replies, authentication, fine-tuning embedding
models, online learning, and cloud deployment.

## 9. Decisions

| Decision | Made by |
|---|---|
| Dataset, English only | user |
| fastembed `BAAI/bge-small-en-v1.5` | user (model choice: Claude) |
| Qdrant in local Docker | user |
| Streamlit UI | user |
| Claude implements everything | user |
| Git with `main` / `development` / feature branches, push regularly | user |
| TF-IDF + LogisticRegression, two separate models | Claude |
| Index the train split only (avoids leakage in precision@5) | Claude |
| Python 3.13, uv, ruff, pytest | Claude |
| Project path `C:/Work-folder/python/ticket-router` | Claude |
