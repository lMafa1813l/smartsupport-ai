"""Rank-based fusion for retrieval scores on different scales."""

from collections import defaultdict
from collections.abc import Sequence
from math import fsum


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Sum reciprocal contributions from one-based ranks, breaking ties by ID."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    contributions: dict[str, list[float]] = defaultdict(list)
    for ranking in rankings:
        for rank, ticket_id in enumerate(ranking, start=1):
            contributions[ticket_id].append(1 / (k + rank))
    scores = [(ticket_id, fsum(values)) for ticket_id, values in contributions.items()]
    return sorted(scores, key=lambda hit: (-hit[1], hit[0]))
