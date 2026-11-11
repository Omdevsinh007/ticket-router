"""Request/response models for the HTTP API (contract: docs/SPEC.md §6)."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

Body = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]
Subject = Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)]


class TicketRequest(BaseModel):
    subject: Subject = ""
    body: Body
    top_k: int = Field(5, ge=1, le=20)
    filter_by_queue: bool = False

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "subject": "Charged twice this month",
                    "body": "I was charged twice for my subscription, please refund the duplicate.",
                    "top_k": 5,
                    "filter_by_queue": False,
                }
            ]
        }
    }


class LabelPrediction(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)


class SimilarTicket(BaseModel):
    ticket_id: int
    score: float
    subject: str
    body_preview: str
    answer: str
    queue: str
    priority: str


class RouteResponse(BaseModel):
    queue: LabelPrediction
    priority: LabelPrediction
    similar_tickets: list[SimilarTicket]
    warnings: list[str] = []


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    models_loaded: bool
    qdrant: Literal["ok", "unavailable", "missing_collection"]
    version: str
