# syntax=docker/dockerfile:1

# ---- build: resolve and install locked deps into /app/.venv ----
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# ---- runtime: same image runs the API (default) or the Streamlit UI ----
FROM python:3.13-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY ui ./ui
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TR_EMBEDDING_CACHE_DIR=/app/.cache/fastembed
RUN mkdir -p /app/.cache/fastembed /app/models && chown -R app:app /app/.cache
USER app
EXPOSE 8000 8501
CMD ["uvicorn", "ticket_router.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
