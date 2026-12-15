"""Lexical retrieval over the text of resolved tickets."""

import re
import unicodedata
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from smartsupport.data import EvalTicket, Ticket


def tokenize(text: str) -> list[str]:
    """Keep Unicode letters and numbers, ignoring case and combining marks."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    normalized = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.findall(r"[^\W_]+", normalized)


class BM25Retriever:
    """Index ticket text with the same tokenizer used for queries."""

    def __init__(self, tickets: Sequence[Ticket]) -> None:
        if any(isinstance(ticket, EvalTicket) for ticket in tickets):
            raise ValueError("Evaluation queries cannot be indexed")
        self._ids = [ticket.id for ticket in tickets]
        if len(set(self._ids)) != len(self._ids):
            raise ValueError("Ticket IDs must be unique")
        corpus = [tokenize(ticket.text) for ticket in tickets]
        self._index = BM25Okapi(corpus) if any(corpus) else None

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Rank only lexical matches, breaking score ties by ticket ID."""
        if k < 0:
            raise ValueError("k must be nonnegative")
        tokens = tokenize(query)
        if not tokens or not k or self._index is None:
            return []

        # In small corpora even an exact match can have zero or negative IDF.
        terms = set(tokens)
        matches = [
            i for i, counts in enumerate(self._index.doc_freqs) if not terms.isdisjoint(counts)
        ]
        if not matches:
            return []
        scores = self._index.get_batch_scores(tokens, matches)
        hits = [(self._ids[i], score) for i, score in zip(matches, scores, strict=True)]
        return sorted(hits, key=lambda hit: (-hit[1], hit[0]))[:k]
