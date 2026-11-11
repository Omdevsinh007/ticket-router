"""Text -> vector. ``Embedder`` is the interface; ``FastEmbedEmbedder`` is the real one."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class FastEmbedEmbedder:
    """fastembed (ONNX, CPU) wrapper. The model is downloaded/loaded on first use."""

    def __init__(
        self, model_name: str, dim: int, cache_dir: str | None = None, batch_size: int = 16
    ):
        self.model_name = model_name
        # small batches = less padding to the longest text in the batch (measured ~1.7x faster)
        self.batch_size = batch_size
        self.dim = dim
        self.cache_dir = cache_dir
        self._model = None

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._load().embed(list(texts), batch_size=self.batch_size)]
