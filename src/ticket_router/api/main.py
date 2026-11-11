"""FastAPI app factory. Run: ``uvicorn ticket_router.api.main:app``."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from qdrant_client import QdrantClient

from ticket_router import __version__
from ticket_router.api.routes import router
from ticket_router.config import Settings, get_settings
from ticket_router.model.predict import ModelsNotFoundError, Predictor
from ticket_router.retrieval.embed import FastEmbedEmbedder

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.predictor = Predictor.from_dir(settings.models_dir)
        except ModelsNotFoundError as exc:
            log.warning("%s", exc)
            app.state.predictor = None
        except Exception:
            log.exception("could not load models from %s", settings.models_dir)
            app.state.predictor = None
        app.state.embedder = FastEmbedEmbedder(
            settings.embedding_model, settings.embedding_dim, settings.embedding_cache_dir
        )
        try:
            app.state.embedder.embed(["warm up"])  # load model now, not on first request
        except Exception as exc:
            log.warning("embedding model warm-up failed: %s", exc)
        api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        app.state.qdrant = QdrantClient(url=settings.qdrant_url, api_key=api_key, timeout=10)
        yield
        app.state.qdrant.close()

    app = FastAPI(
        title="Smart Support-Ticket Router",
        version=__version__,
        description="Predicts queue + priority for a support ticket and finds similar tickets.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.include_router(router)
    return app


app = create_app()
