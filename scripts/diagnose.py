"""Compare calibrated models on synthetic scenarios without saving an artifact."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity

from smartsupport.adapters.embedders import FastEmbedEmbedder
from smartsupport.config import Settings
from smartsupport.data import load_jsonl
from smartsupport.domain.models import Ticket
from smartsupport.domain.ports import Embedder

if __package__:
    from . import train
else:
    import train

PROBES = Path("data/eval/ood_probes.jsonl")
C_VALUES = (0.5, 1.0, 3.0, 10.0)
THRESHOLDS = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
Floats = NDArray[np.float64]


@dataclass(frozen=True)
class Scores:
    """Held-out results for one head, in query order."""

    correct: NDArray[np.bool_]
    confidence: Floats
    macro_f1: float


def score(truth: list[str], classes: NDArray[np.str_], probabilities: Floats) -> Scores:
    """Use the calibrated argmax and its probability, just as in predict()."""
    predicted = classes[probabilities.argmax(axis=1)]
    return Scores(
        predicted == np.asarray(truth),
        probabilities.max(axis=1),
        float(f1_score(truth, predicted, labels=classes, average="macro", zero_division=0)),
    )


def mean(values: Floats) -> str:
    """A missing subgroup has no defined mean."""
    return f"{values.mean():.6f}" if values.size else "n/a"


def print_metrics(C: float, head: str, scores: Scores) -> None:
    """Report accuracy, macro-F1 and confidence conditional on correctness."""
    ok, conf = scores.correct, scores.confidence
    print(
        f"{C:4.1f} {head:8} {ok.mean():.6f} {scores.macro_f1:.6f} {mean(conf)} "
        f"{mean(conf[ok])} {mean(conf[~ok])} {(conf >= 0.99).mean():.6f}"
    )


def print_curve(C: float, category: Scores) -> None:
    """Only category confidence controls abstention in the API."""
    print(f"Category C={C} | threshold accepted coverage selective_accuracy abstention")
    for threshold in THRESHOLDS:
        accepted = category.confidence >= threshold
        coverage = accepted.mean()
        correct = category.correct[accepted]
        accuracy = f"{correct.mean():.2%}" if correct.size else "n/a"
        print(
            f"{threshold:.2f} {accepted.sum():3d} {coverage:7.2%} {accuracy:>7} {1 - coverage:7.2%}"
        )


def max_cosine(queries: Floats, reference: Floats) -> Floats:
    """Compare each query only with the supplied reference corpus."""
    return cosine_similarity(queries, reference).max(axis=1)


def print_cosines(label: str, values: Floats) -> None:
    """Summarize nearest-neighbor similarities for one slice of the holdout."""
    if not values.size:
        print(f"{label} 0 n/a n/a n/a n/a")
        return
    p5, p25, p50 = np.percentile(values, [5, 25, 50])
    print(f"{label} {values.size:2d} {mean(values)} {p5:.6f} {p25:.6f} {p50:.6f}")


def validate(tickets: list[Ticket], embeddings: Floats, seed: int) -> float:
    """Fix one split for every candidate and select on internal labels alone."""
    fit, val = train.grouped_split(tickets, seed)
    training = [tickets[i] for i in fit]
    held_out = [tickets[i] for i in val]
    train_groups = {train.case_id(t) for t in training}
    val_groups = {train.case_id(t) for t in held_out}
    print(
        f"Synthetic seed={seed} | tickets/scenarios: train={len(fit)}/{len(train_groups)} "
        f"holdout={len(val)}/{len(val_groups)} shared={len(train_groups & val_groups)}"
    )
    print("   C head     accuracy macro_F1 conf_all conf_ok  conf_err p>=0.99")
    results = {}
    for C in C_VALUES:
        model = train.fit_classifier(training, embeddings[fit], C=C)
        category, priority = model.predict_proba(embeddings[val])
        cat = score([t.category for t in held_out], model.category_head.classes_, category)
        pri = score([t.priority for t in held_out], model.priority_head.classes_, priority)
        results[C] = (cat, pri)
        print_metrics(C, "category", cat)
        print_metrics(C, "priority", pri)

    best = max(
        results,
        key=lambda c: (results[c][0].macro_f1, results[c][1].macro_f1, c == 1.0),
    )
    print(f"Best C={best} by macro_F1 (category, then priority, then prefer C=1.0)")
    for C in dict.fromkeys((1.0, best)):
        print_curve(C, results[C][0])

    nearest = max_cosine(embeddings[val], embeddings[fit])
    print("Max cosine vs train | C head outcome n mean p5 p25 p50")
    print_cosines("all", nearest)
    for C, heads in results.items():
        for name, scores in zip(("category", "priority"), heads, strict=True):
            print_cosines(f"{C:4.1f} {name} ok ", nearest[scores.correct])
            print_cosines(f"{C:4.1f} {name} err", nearest[~scores.correct])
    return best


def load_probes() -> list[str]:
    """Read held-out probes only when explicitly requested."""
    return [
        json.loads(line)["text"]
        for line in PROBES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def report_ood(tickets: list[Ticket], embeddings: Floats, embedder: Embedder, best: float) -> None:
    """Refit on synthetic data alone. Probes only enter prediction and cosine search."""
    if not PROBES.is_file():
        print("OOD probes unavailable")
        return
    texts = load_probes()
    if not texts:
        print("No OOD probes")
        return
    vectors = np.asarray(embedder.embed(texts))
    nearest = max_cosine(vectors, embeddings)
    print(f"OOD n={len(texts)} vs synthetic n={len(tickets)} | mean p50 max")
    print(f"max_cosine {mean(nearest)} {np.median(nearest):.6f} {nearest.max():.6f}")
    for C in dict.fromkeys((1.0, best)):
        model = train.fit_classifier(tickets, embeddings, C=C)
        probabilities, _ = model.predict_proba(vectors)
        categories = model.category_head.classes_[probabilities.argmax(axis=1)]
        confidence = probabilities.max(axis=1)
        print(
            f"C={C} confidence {mean(confidence)} {np.median(confidence):.6f} "
            f"{confidence.max():.6f}"
        )
        print("category | confidence | max_cosine | text")
        for row in zip(categories, confidence, nearest, texts, strict=True):
            label, conf, cosine, text = row
            print(f"{label} | {conf:.6f} | {cosine:.6f} | {text}")


def main() -> None:
    """Embed once and finish candidate selection before opening the optional probes."""
    settings = Settings()
    print(f"FastEmbedEmbedder: {settings.embedding_model}")
    tickets = load_jsonl(train.SOURCE, Ticket)
    embedder = FastEmbedEmbedder()
    embeddings = np.asarray(embedder.embed([t.text for t in tickets]))
    best = validate(tickets, embeddings, settings.random_seed)
    report_ood(tickets, embeddings, embedder, best)


if __name__ == "__main__":
    main()
