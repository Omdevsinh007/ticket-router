import math

import pytest

from tests.fakes import HashingEmbedder
from ticket_router.retrieval.embed import Embedder, FastEmbedEmbedder


def test_fake_embedder_shape_and_determinism():
    """T3.1: fake embedder satisfies the Embedder protocol, is deterministic and normalised."""
    emb = HashingEmbedder(dim=384)
    assert isinstance(emb, Embedder)
    a = emb.embed(["refund my payment", "server error"])
    b = emb.embed(["refund my payment", "server error"])
    assert a == b
    assert len(a) == 2 and all(len(v) == 384 for v in a)
    assert math.isclose(sum(x * x for x in a[0]), 1.0, rel_tol=1e-6)


def test_fastembed_embedder_is_lazy():
    """T3.1: constructing FastEmbedEmbedder does not load (download) the model."""
    emb = FastEmbedEmbedder("BAAI/bge-small-en-v1.5", dim=384)
    assert isinstance(emb, Embedder)
    assert emb._model is None


@pytest.mark.slow
def test_fastembed_real_model():
    """T3.1: real fastembed model returns 384-dim float vectors (downloads ~130 MB)."""
    emb = FastEmbedEmbedder("BAAI/bge-small-en-v1.5", dim=384)
    vecs = emb.embed(["I was charged twice", "server crashed"])
    assert len(vecs) == 2 and len(vecs[0]) == 384
    assert all(isinstance(x, float) for x in vecs[0])
