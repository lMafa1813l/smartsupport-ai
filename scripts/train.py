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

if __package__:
    from .generate_synthetic import CASES
else:
    from generate_synthetic import CASES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/synthetic/tickets.jsonl"
OUTPUT = ROOT / "models/classifier.joblib"
SCENARIOS = {
    (category, resolution): f"{category}:{scenario}"
    for (category, _), cases in CASES.items()
    for scenario, _, _, resolution in cases
}


def case_id(ticket: Ticket) -> str:
    """Look up the reviewed scenario, independently of language, impact and row order."""
    try:
        return SCENARIOS[ticket.category, ticket.resolution]
    except KeyError as exc:
        raise ValueError(f"Unknown synthetic scenario for {ticket.id}") from exc


def grouped_split(tickets: list[Ticket], seed: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Use the first category-stratified fold for both training checks and diagnostics."""
    categories = [ticket.category for ticket in tickets]
    groups = [case_id(ticket) for ticket in tickets]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return next(splitter.split(tickets, categories, groups))


def fit_classifier(
    tickets: list[Ticket], embeddings: NDArray[np.float64], *, C: float = 1.0
) -> CalibratedTicketClassifier:
    """Compute calibration folds within the supplied training subset."""
    return CalibratedTicketClassifier(C=C).fit(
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
    print(f"Synthetic tickets: {len(tickets)}, scenarios: {len(set(groups))}")
    print("Category:", dict(sorted(Counter(categories).items())))
    print("Priority:", dict(sorted(Counter(t.priority for t in tickets).items())))
    embeddings = np.asarray(FastEmbedEmbedder().embed([t.text for t in tickets]))

    seed = Settings().random_seed
    train, holdout = grouped_split(tickets, seed)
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
