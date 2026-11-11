# Learning Guide

Read the matching section before (or right after) each milestone. You should be able to
explain every line of the project in an interview. Each section ends with the questions to
test yourself.

## M0 — Python project tooling

- uv projects: https://docs.astral.sh/uv/concepts/projects/
- pydantic-settings: https://docs.pydantic.dev/latest/concepts/pydantic_settings/
- pytest fixtures and markers: https://docs.pytest.org/en/stable/how-to/fixtures.html , https://docs.pytest.org/en/stable/how-to/mark.html
- Ruff: https://docs.astral.sh/ruff/

Self-check: why a `src/` layout? What does `lru_cache` on `get_settings` buy you?

## M1 — Data handling

- pandas user guide (IO, indexing, missing data): https://pandas.pydata.org/docs/user_guide/index.html
- scikit-learn `train_test_split` (stratify): https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
- Common pitfalls and data leakage: https://scikit-learn.org/stable/common_pitfalls.html

Self-check: what goes wrong if you fit the TF-IDF on all the data before splitting? Why
stratify by queue?

## M2 — Text classification with scikit-learn

- Working with text data (tutorial): https://scikit-learn.org/stable/tutorial/text_analytics/working_with_text_data.html
- Text feature extraction / TF-IDF: https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction
- Pipelines: https://scikit-learn.org/stable/modules/compose.html#pipeline
- Logistic regression: https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- Metrics (F1, averaging, confusion matrix): https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics
- Dummy estimators (baselines): https://scikit-learn.org/stable/modules/model_evaluation.html#dummy-estimators
- Model persistence: https://scikit-learn.org/stable/model_persistence.html
- Probability calibration (what "confidence" really means): https://scikit-learn.org/stable/modules/calibration.html

Self-check: macro-F1 vs. accuracy on imbalanced classes? What does `class_weight="balanced"`
change? Why is `predict_proba` not a guaranteed probability?

## M3 — Embeddings and Qdrant

- fastembed: https://qdrant.github.io/fastembed/
- Qdrant concepts (collections, points, payload, filtering): https://qdrant.tech/documentation/concepts/
- Qdrant query API: https://qdrant.tech/documentation/concepts/search/
- Python client (local `:memory:` mode): https://python-client.qdrant.tech/
- Model card, BAAI/bge-small-en-v1.5: https://huggingface.co/BAAI/bge-small-en-v1.5

Self-check: why cosine distance? Why index only the train split? What is precision@k
measuring here, and what does it miss?

## M4 — FastAPI

- Tutorial: https://fastapi.tiangolo.com/tutorial/
- Dependencies and overrides for tests: https://fastapi.tiangolo.com/advanced/testing-dependencies/
- Lifespan events: https://fastapi.tiangolo.com/advanced/events/
- Testing: https://fastapi.tiangolo.com/tutorial/testing/

Self-check: why load models in the lifespan rather than per request? How does
`dependency_overrides` make tests fast?

## M5 — UI, Docker, CI

- Streamlit API reference: https://docs.streamlit.io/develop/api-reference
- Streamlit app testing: https://docs.streamlit.io/develop/concepts/app-testing
- uv in Docker: https://docs.astral.sh/uv/guides/integration/docker/
- Docker Compose: https://docs.docker.com/compose/
- uv in GitHub Actions: https://docs.astral.sh/uv/guides/integration/github/

Self-check: how does the `ui` container reach the `api` container? What does `uv sync --locked` guarantee?
