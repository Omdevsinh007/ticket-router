"""FastAPI dependencies. Objects are created once in the app lifespan and kept on
``app.state``; tests replace them with ``app.dependency_overrides``."""

from fastapi import Request
from qdrant_client import QdrantClient

from ticket_router.config import Settings
from ticket_router.model.predict import Predictor
from ticket_router.retrieval.embed import Embedder


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_predictor(request: Request) -> Predictor | None:
    return getattr(request.app.state, "predictor", None)


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_qdrant(request: Request) -> QdrantClient:
    return request.app.state.qdrant
