"""Streamlit demo for the Smart Support-Ticket Router.

Run: ``uv run python -m streamlit run ui/app.py`` (API must be running at TR_API_URL).
"""

import streamlit as st

from ticket_router.client import ApiError, call_api, get_health
from ticket_router.config import get_settings

EXAMPLES = {
    "(write your own)": ("", ""),
    "Double charge": (
        "Charged twice this month",
        "Hello, my credit card was charged twice for the November invoice of our subscription. "
        "Please refund the duplicate payment.",
    ),
    "Server outage": (
        "Production down",
        "Since 9am our dashboard returns 502 errors and none of our users can log in. "
        "This is blocking our whole team.",
    ),
    "Return request": (
        "Return a damaged item",
        "The headphones I ordered arrived with a broken left speaker. How can I return them "
        "and get a replacement?",
    ),
}

st.set_page_config(page_title="Ticket Router", page_icon="🎫", layout="wide")

api_url = get_settings().api_url
with st.sidebar:
    st.header("API")
    st.caption(api_url)
    health = get_health(api_url)
    if health is None:
        st.error("API not reachable")
    elif health["status"] == "ok":
        st.success("API healthy")
    else:
        st.warning(
            f"API degraded — models loaded: {health['models_loaded']}, qdrant: {health['qdrant']}"
        )
    st.markdown("[Swagger docs](http://localhost:8000/docs)")

st.title("🎫 Smart Support-Ticket Router")
st.caption("Predicts the queue and priority of a ticket and finds similar past tickets.")

example = st.selectbox("Example ticket", list(EXAMPLES))
ex_subject, ex_body = EXAMPLES[example]

with st.form("ticket"):
    subject = st.text_input("Subject", value=ex_subject, max_chars=300)
    body = st.text_area("Body", value=ex_body, height=160, max_chars=10_000)
    col1, col2 = st.columns(2)
    top_k = col1.slider("Similar tickets", 1, 20, 5)
    filter_by_queue = col2.checkbox("Only show tickets from the predicted queue")
    submitted = st.form_submit_button("Route ticket", type="primary")

if submitted:
    if not body.strip():
        st.error("Please enter the ticket body.")
        st.stop()
    payload = {
        "subject": subject,
        "body": body,
        "top_k": top_k,
        "filter_by_queue": filter_by_queue,
    }
    try:
        with st.spinner("Routing…"):
            result = call_api(api_url, payload)
    except ApiError as exc:
        st.error(str(exc))
        st.stop()

    for warning in result.get("warnings", []):
        st.warning(warning)

    left, right = st.columns(2)
    for col, key, title in ((left, "queue", "Queue"), (right, "priority", "Priority")):
        pred = result[key]
        col.metric(title, pred["label"])
        col.progress(pred["confidence"], text=f"confidence {pred['confidence']:.0%}")

    st.subheader(f"Similar tickets ({len(result['similar_tickets'])})")
    for hit in result["similar_tickets"]:
        label = f"{hit['score']:.2f} · {hit['subject'] or '(no subject)'} · {hit['queue']}"
        with st.expander(label):
            st.markdown(f"**Priority:** {hit['priority']}  ·  **Ticket #{hit['ticket_id']}**")
            st.markdown("**Ticket**")
            st.text(hit["body_preview"])
            st.markdown("**Answer**")
            st.text(hit["answer"] or "(no answer)")
