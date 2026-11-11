"""HTTP routes: ``GET /health`` and ``POST /tickets/route``."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from qdrant_client import QdrantClient

from ticket_router import __version__
from ticket_router.api import deps
from ticket_router.api.schemas import (
    HealthResponse,
    LabelPrediction,
    RouteResponse,
    SimilarTicket,
    TicketRequest,
)
from ticket_router.config import Settings
from ticket_router.data.preprocess import build_text
from ticket_router.model.predict import Predictor
from ticket_router.retrieval.embed import Embedder
from ticket_router.retrieval.search import SimilarHit, search_similar

log = logging.getLogger(__name__)
router = APIRouter()

PREVIEW_CHARS = 200

PredictorDep = Annotated[Predictor | None, Depends(deps.get_predictor)]
EmbedderDep = Annotated[Embedder, Depends(deps.get_embedder)]
QdrantDep = Annotated[QdrantClient, Depends(deps.get_qdrant)]
SettingsDep = Annotated[Settings, Depends(deps.get_settings)]


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health(predictor: PredictorDep, qdrant: QdrantDep, settings: SettingsDep) -> HealthResponse:
    try:
        exists = qdrant.collection_exists(settings.collection_name)
        qdrant_status = "ok" if exists else "missing_collection"
    except Exception:
        qdrant_status = "unavailable"
    models_loaded = predictor is not None
    ok = models_loaded and qdrant_status == "ok"
    return HealthResponse(
        status="ok" if ok else "degraded",
        models_loaded=models_loaded,
        qdrant=qdrant_status,
        version=__version__,
    )


def _to_similar(hit: SimilarHit) -> SimilarTicket:
    p = hit.payload
    return SimilarTicket(
        ticket_id=hit.ticket_id,
        score=round(hit.score, 4),
        subject=p.get("subject", ""),
        body_preview=p.get("body", "")[:PREVIEW_CHARS],
        answer=p.get("answer", ""),
        queue=p.get("queue", ""),
        priority=p.get("priority", ""),
    )


@router.post("/tickets/route", response_model=RouteResponse, tags=["tickets"])
def route_ticket(
    req: TicketRequest,
    predictor: PredictorDep,
    embedder: EmbedderDep,
    qdrant: QdrantDep,
    settings: SettingsDep,
) -> RouteResponse:
    """Predict queue + priority and return the most similar past tickets."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Run `make train`.")

    text = build_text(req.subject, req.body)
    preds = predictor.predict(text)

    warnings: list[str] = []
    similar: list[SimilarTicket] = []
    try:
        hits = search_similar(
            qdrant,
            embedder,
            text,
            settings.collection_name,
            top_k=req.top_k,
            queue=preds["queue"].label if req.filter_by_queue else None,
        )
        similar = [_to_similar(h) for h in hits]
    except Exception as exc:
        log.warning("similar-ticket search failed: %s", exc)
        warnings.append("Similar-ticket search is unavailable.")

    return RouteResponse(
        queue=LabelPrediction(**vars(preds["queue"])),
        priority=LabelPrediction(**vars(preds["priority"])),
        similar_tickets=similar,
        warnings=warnings,
    )
