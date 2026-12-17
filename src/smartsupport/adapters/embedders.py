"""Deterministic test embeddings and lazy ONNX inference."""

from collections.abc import Sequence
from functools import cached_property
from hashlib import shake_256
from typing import TYPE_CHECKING

import numpy as np

from smartsupport.config import Settings

if TYPE_CHECKING:
    from fastembed import TextEmbedding


class FakeEmbedder:
    """Hash each input independently of Python hash randomization."""

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return unit vectors without network access."""
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        digest = shake_256(text.encode()).digest(self.dimension)
        vector = np.frombuffer(digest, dtype=np.uint8) - 127.5
        return (vector / np.linalg.norm(vector)).tolist()


class FastEmbedEmbedder:
    """Load the configured model once on the first nonempty batch."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings

    @cached_property
    def _model(self) -> "TextEmbedding":
        from fastembed import TextEmbedding

        settings = self._settings or Settings()
        return TextEmbedding(
            model_name=settings.embedding_model,
            cache_dir=settings.fastembed_cache_dir,
            local_files_only=settings.fastembed_local_files_only,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts in input order."""
        if not texts:
            return []
        return [vector.tolist() for vector in self._model.embed(list(texts))]
