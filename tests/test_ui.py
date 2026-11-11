import json
from pathlib import Path

import httpx
import pytest

from ticket_router.client import ApiError, call_api, get_health

APP = Path(__file__).resolve().parents[1] / "ui" / "app.py"


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_call_api_posts_payload():
    """T5.1: call_api POSTs the payload as JSON to /tickets/route and returns the JSON body."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["json"] = json.loads(request.content)
        return httpx.Response(200, json={"queue": {"label": "x", "confidence": 1.0}})

    payload = {"subject": "s", "body": "b", "top_k": 3, "filter_by_queue": False}
    out = call_api("http://api:8000", payload, client=_client(handler))
    assert seen == {"url": "http://api:8000/tickets/route", "json": payload}
    assert out["queue"]["label"] == "x"


def test_call_api_raises_on_503():
    """T5.1: a 503 becomes ApiError carrying the server's detail message."""

    def handler(request):
        return httpx.Response(503, json={"detail": "Models not loaded. Run `make train`."})

    with pytest.raises(ApiError, match="make train"):
        call_api("http://api:8000", {"body": "b"}, client=_client(handler))


def test_call_api_raises_on_connection_error():
    """T5.1: an unreachable API becomes ApiError (not a raw httpx exception)."""

    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError, match="reach"):
        call_api("http://api:8000", {"body": "b"}, client=_client(handler))


def test_get_health_returns_none_when_down():
    """T5.1: health check returns None instead of raising when the API is down."""

    def handler(request):
        raise httpx.ConnectError("refused")

    assert get_health("http://api:8000", client=_client(handler)) is None


def test_streamlit_app_renders_without_exception():
    """T5.1: smoke test - the page renders its form without errors (API not called)."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert at.text_area  # ticket body input exists
