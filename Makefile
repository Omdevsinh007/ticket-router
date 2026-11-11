PY := uv run python

.PHONY: setup lint format test test-all data prepare train index bench run ui up down

setup:            ## install pinned deps into .venv
	uv sync --locked

lint:             ## ruff lint + format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

test:             ## fast, offline tests
	$(PY) -m pytest

test-all:         ## include slow tests (downloads the embedding model)
	$(PY) -m pytest -m ""

data:             ## download pinned dataset CSVs into data/raw
	$(PY) scripts/download_data.py

prepare:          ## clean + split -> data/processed/tickets.parquet
	$(PY) scripts/prepare.py

train:            ## train + evaluate -> models/, reports/
	$(PY) scripts/train.py

index:            ## embed train split into Qdrant + precision@5
	$(PY) scripts/index.py

bench:            ## latency benchmark against a running API
	$(PY) scripts/bench.py

run:              ## API on :8000 with reload
	$(PY) -m uvicorn ticket_router.api.main:app --reload --port 8000

ui:               ## Streamlit on :8501
	$(PY) -m streamlit run ui/app.py

up:
	docker compose up -d --build

down:
	docker compose down
