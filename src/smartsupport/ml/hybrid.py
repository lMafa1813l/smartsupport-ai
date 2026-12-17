"""Rank-based fusion for retrieval scores on different scales."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import fsum


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    tie_breaker_scores: Mapping[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Break equal rank sums by descending secondary score, then ascending ID."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    contributions: dict[str, list[float]] = defaultdict(list)
    for ranking in rankings:
        for rank, ticket_id in enumerate(ranking, start=1):
            contributions[ticket_id].append(1 / (k + rank))
    scores = [(ticket_id, fsum(values)) for ticket_id, values in contributions.items()]

    def sort_key(hit: tuple[str, float]) -> tuple[float, float, str]:
        ticket_id, score = hit
        secondary = tie_breaker_scores[ticket_id] if tie_breaker_scores is not None else 0.0
        return -score, -secondary, ticket_id

    return sorted(scores, key=sort_key)
