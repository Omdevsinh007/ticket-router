# Resume bullets (templates)

Every `[metric]` must be copied from `reports/metrics.json` after a real run. Never round up,
and never invent a number. The source key for each placeholder is in brackets.

1. Built a support-ticket routing service that classifies tickets into [10] queues and 3
   priority levels with scikit-learn (TF-IDF + logistic regression). It reaches
   [queue.model.macro_f1] macro-F1 against a [queue.baseline.macro_f1] most-frequent baseline
   on [dataset.test_rows] held-out tickets.
2. Added semantic search over [retrieval.indexed_points] past tickets using fastembed
   (bge-small) and Qdrant with payload filtering, which surfaces similar resolved tickets with
   [retrieval.precision_at_5] precision@5 (same-queue).
3. Shipped it as a FastAPI service with a Streamlit UI on Docker Compose. It has
   [N] tests (offline: an in-memory Qdrant and a fake embedder), GitHub Actions CI (ruff,
   pytest, Docker build), and [latency.p95_ms] ms p95 latency on a laptop CPU.

Short variant for the skills line: *Python, scikit-learn, pandas, FastAPI, Qdrant, fastembed,
Streamlit, Docker, pytest, GitHub Actions*.
