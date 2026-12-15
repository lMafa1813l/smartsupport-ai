"""Exact cosine search in memory."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


class NumpyVectorStore:
    """Keep one unit vector per ticket, breaking ties by insertion order."""

    def __init__(self) -> None:
        self._vectors: dict[str, NDArray[np.float64]] = {}

    def _normalize(self, values: Sequence[float]) -> NDArray[np.float64]:
        vector = np.asarray(values, dtype=np.float64)
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError("Expected a finite, nonempty vector")
        if self._vectors and vector.shape != next(iter(self._vectors.values())).shape:
            raise ValueError("Inconsistent vector dimension")
        scale = np.max(np.abs(vector))
        if scale == 0:
            raise ValueError("Cosine is undefined for zero vectors")
        scaled = vector / scale
        return scaled / np.linalg.norm(scaled)

    def add(self, ticket_id: str, vector: Sequence[float]) -> None:
        """Insert or replace a ticket vector."""
        self._vectors[ticket_id] = self._normalize(vector)

    def cosine(self, ticket_id: str, query: Sequence[float]) -> float:
        """Compare a query to a stored unit vector without ranking the corpus again."""
        return float(np.clip(self._vectors[ticket_id] @ self._normalize(query), -1, 1))

    def search(self, query: Sequence[float], k: int) -> list[tuple[str, float]]:
        """Rank by cosine similarity, clipping floating point roundoff."""
        if k < 0:
            raise ValueError("k must be nonnegative")
        if not self._vectors or k == 0:
            return []
        unit = self._normalize(query)
        ids = list(self._vectors)
        scores = np.clip(np.stack(list(self._vectors.values())) @ unit, -1, 1)
        indices = np.argsort(-scores, kind="stable")[:k]
        return [(ids[i], float(scores[i])) for i in indices]
