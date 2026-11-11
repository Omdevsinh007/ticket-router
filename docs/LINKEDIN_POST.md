# LinkedIn post (outline)

Fill the `[...]` placeholders from `reports/metrics.json`. Attach `docs/img/architecture.png`
(a screenshot of the Mermaid diagram) or the demo GIF.

---

**Hook (1–2 lines)**
Support teams lose time deciding *who* should handle a ticket. I built a small service that
does the first triage automatically. 🎫

**Problem**
- Free-text tickets need a queue, a priority, and ideally a pointer to how a similar ticket
  was solved before.

**Approach**
- Classic ML first: TF-IDF + logistic regression (scikit-learn) for queue and priority. It is
  fast, explainable, and has a real baseline to compare against.
- Semantic search: fastembed embeddings stored in Qdrant, which return the top-5 similar past
  tickets and their answers, with an optional filter to the predicted queue.
- FastAPI + Streamlit + Docker Compose. One command runs everything.

**Results** (on [dataset.test_rows] held-out tickets)
- Queue macro-F1: [queue.model.macro_f1] (baseline [queue.baseline.macro_f1])
- Priority macro-F1: [priority.model.macro_f1] (baseline [priority.baseline.macro_f1])
- Similar-ticket precision@5: [retrieval.precision_at_5]
- p95 latency: [latency.p95_ms] ms on a laptop CPU

**What I learned**
- Why macro-F1 matters more than accuracy on imbalanced classes.
- What the confusion matrix showed: [the queues that overlap most, e.g. Technical vs. IT Support].
- Designing for testability: a fake embedder + in-memory Qdrant keep the tests offline and fast.
- [one honest limitation, e.g. the dataset is synthetic, so real-world accuracy is unknown]

**Link**
Repo: [github.com/<you>/ticket-router]

#Python #MachineLearning #scikitlearn #VectorSearch #Qdrant #FastAPI
