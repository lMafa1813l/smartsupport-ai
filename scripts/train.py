"""Train and save both calibrated heads using only synthetic ticket text."""

from collections import Counter
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedGroupKFold

from smartsupport.adapters.embedders import FastEmbedEmbedder
from smartsupport.config import Settings
from smartsupport.data import load_jsonl
from smartsupport.domain.models import Ticket
from smartsupport.ml.classifier import CalibratedTicketClassifier

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/synthetic/tickets.jsonl"
OUTPUT = ROOT / "models/classifier.joblib"


def case_id(ticket: Ticket) -> str:
    """The generator reuses one resolution across all impacts of a base case."""
    return f"{ticket.category}:{ticket.lang}:{ticket.resolution}"


def fit_classifier(
    tickets: list[Ticket], embeddings: NDArray[np.float64]
) -> CalibratedTicketClassifier:
    """Compute calibration folds within the supplied training subset."""
    return CalibratedTicketClassifier().fit(
        embeddings,
        [ticket.category for ticket in tickets],
        [ticket.priority for ticket in tickets],
        groups=[case_id(ticket) for ticket in tickets],
    )


def check_confidence(head: str, probabilities: NDArray[np.float64]) -> None:
    """Report held-out confidence and reject invalid, constant or saturated output."""
    if not (
        np.all((0 <= probabilities) & (probabilities <= 1))
        and np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError(f"Invalid calibrated probabilities for {head}")
    confidence = probabilities.max(axis=1)
    saturated = np.mean(confidence >= 0.99)
    print(
        f"{head} confidence: mean={confidence.mean():.6f}, median={np.median(confidence):.6f}, "
        f"min={confidence.min():.6f}, proportion >= 0.99={saturated:.6f}"
    )
    if np.allclose(confidence, confidence[0]) or saturated == 1:
        raise ValueError(f"Degenerate calibrated confidence for {head}")


def main() -> None:
    """Hold out one grouped fold for sanity, then refit on all synthetic cases."""
    tickets = load_jsonl(SOURCE, Ticket)
    categories = [ticket.category for ticket in tickets]
    groups = [case_id(ticket) for ticket in tickets]
    print(f"Synthetic tickets: {len(tickets)}, base cases: {len(set(groups))}")
    print("Category:", dict(sorted(Counter(categories).items())))
    print("Priority:", dict(sorted(Counter(t.priority for t in tickets).items())))
    embeddings = np.asarray(FastEmbedEmbedder().embed([t.text for t in tickets]))

    seed = Settings().random_seed
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train, holdout = next(splitter.split(embeddings, categories, groups))
    print(f"Grouped sanity check (seed={seed}): train={len(train)}, holdout={len(holdout)}")
    sanity = fit_classifier([tickets[i] for i in train], embeddings[train])
    category, priority = sanity.predict_proba(embeddings[holdout])
    check_confidence("Category", category)
    check_confidence("Priority", priority)

    classifier = fit_classifier(tickets, embeddings)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    classifier.save(OUTPUT)
    print(f"Trained on {len(tickets)} tickets. Saved {OUTPUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
