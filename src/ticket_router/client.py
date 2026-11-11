"""Small HTTP client for the router API (used by the Streamlit UI and the benchmark)."""

import httpx


class ApiError(RuntimeError):
    """The API could not be reached or returned an error."""


def _detail(resp: httpx.Response) -> str:
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        detail = resp.text
    return detail if isinstance(detail, str) else str(detail)


def call_api(
    api_url: str, payload: dict, client: httpx.Client | None = None, timeout: float = 30.0
) -> dict:
    """POST ``payload`` to ``{api_url}/tickets/route`` and return the JSON response."""
    client = client or httpx.Client(timeout=timeout)
    url = f"{api_url.rstrip('/')}/tickets/route"
    try:
        resp = client.post(url, json=payload)
    except httpx.HTTPError as exc:
        raise ApiError(f"Could not reach the API at {api_url}: {exc}") from exc
    if resp.status_code != 200:
        raise ApiError(f"API error {resp.status_code}: {_detail(resp)}")
    return resp.json()


def get_health(api_url: str, client: httpx.Client | None = None) -> dict | None:
    """Return ``/health`` JSON, or ``None`` if the API is unreachable."""
    client = client or httpx.Client(timeout=5.0)
    try:
        resp = client.get(f"{api_url.rstrip('/')}/health")
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError:
        return None
