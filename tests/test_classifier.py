"""Fast checks for calibration, case isolation and persistence."""

from pathlib import Path
from typing import get_args

import joblib
import numpy as np
import pytest
import sklearn

from smartsupport.adapters.embedders import FakeEmbedder
from smartsupport.domain.models import Category, Priority
from smartsupport.domain.ports import Classifier
from smartsupport.ml.classifier import CalibratedTicketClassifier

CASES = [(category, i) for category in get_args(Category) for i in range(5)]
GROUPS = [f"{category}-{i}" for category, i in CASES for _ in get_args(Priority)]
CATEGORIES = [category for category, _ in CASES for _ in get_args(Priority)]
PRIORITIES = list(get_args(Priority)) * len(CASES)
VECTORS = FakeEmbedder(16).embed([f"ticket {i}" for i in range(len(GROUPS))])


def train() -> CalibratedTicketClassifier:
    return CalibratedTicketClassifier(
        embedding_model="fake", seed=42, cv=3, confidence_threshold=0.60
    ).fit(VECTORS, CATEGORIES, PRIORITIES, groups=GROUPS)


@pytest.fixture(scope="module")
def classifier() -> CalibratedTicketClassifier:
    return train()


def test_probabilities_and_prediction(classifier: CalibratedTicketClassifier) -> None:
    category, priority = classifier.predict_proba(VECTORS)
    for probabilities in (category, priority):
        assert np.all((0 <= probabilities) & (probabilities <= 1))
        assert probabilities.sum(axis=1) == pytest.approx(np.ones(len(VECTORS)))

    port: Classifier = classifier
    result = port.predict(VECTORS[0])
    assert result.category == classifier.category_head.classes_[category[0].argmax()]
    assert result.priority == classifier.priority_head.classes_[priority[0].argmax()]
    assert result.confidence == pytest.approx(category[0].max())
    assert result.priority_confidence == pytest.approx(priority[0].max())


@pytest.mark.parametrize(
    "confidence, priority_confidence, review",
    [(0.59, 0.99, True), (0.60, 0.50, False), (0.61, 0.50, False)],
)
def test_review_boundary(
    classifier: CalibratedTicketClassifier,
    monkeypatch: pytest.MonkeyPatch,
    confidence: float,
    priority_confidence: float,
    review: bool,
) -> None:
    category = np.array([[confidence, 1 - confidence, 0, 0, 0, 0]])
    priority = np.array([[priority_confidence, 1 - priority_confidence, 0, 0]])
    monkeypatch.setattr(classifier, "predict_proba", lambda _: (category, priority))
    result = classifier.predict([0.0] * 16)
    assert result.confidence == confidence
    assert result.priority_confidence == priority_confidence
    assert result.needs_human_review is review


def test_threshold_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.75")
    classifier = CalibratedTicketClassifier()
    assert classifier.needs_human_review(0.74)
    assert not classifier.needs_human_review(0.75)
    assert not CalibratedTicketClassifier(confidence_threshold=0.0).needs_human_review(0.0)


def test_grouped_calibration(classifier: CalibratedTicketClassifier) -> None:
    groups = np.asarray(GROUPS)
    for head in (classifier.category_head, classifier.priority_head):
        assert len(head.cv) == 3
        for training, calibration in head.cv:
            assert set(groups[training]).isdisjoint(groups[calibration])


def test_regularization_for_both_heads(tmp_path: Path) -> None:
    assert CalibratedTicketClassifier().C == 1.0
    model = CalibratedTicketClassifier(embedding_model="fake", cv=3, C=3.0).fit(
        VECTORS, CATEGORIES, PRIORITIES, groups=GROUPS
    )
    for head in (model.category_head, model.priority_head):
        assert all(fold.estimator.C == 3.0 for fold in head.calibrated_classifiers_)
    path = tmp_path / "classifier.joblib"
    model.save(path)
    assert CalibratedTicketClassifier.load(path, "fake").C == 3.0


@pytest.mark.parametrize("C", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_regularization(C: float) -> None:
    with pytest.raises(ValueError, match="C must be positive"):
        CalibratedTicketClassifier(C=C)


def test_invalid_cv() -> None:
    with pytest.raises(ValueError, match="cv=5"):
        CalibratedTicketClassifier().fit(
            VECTORS[:8], ["Billing"] * 4 + ["Bug Report"] * 4, PRIORITIES[:8]
        )
    with pytest.raises(ValueError, match="every class"):
        CalibratedTicketClassifier(cv=3).fit(VECTORS, CATEGORIES, PRIORITIES, groups=CATEGORIES)


def test_round_trip(
    classifier: CalibratedTicketClassifier, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "classifier.joblib"
    classifier.save(path)
    metadata = joblib.load(path)["metadata"]
    assert metadata["embedding_model"] == "fake"
    assert metadata["embedding_dim"] == 16
    assert metadata["sklearn_version"] == sklearn.__version__
    assert metadata["category_classes"] == sorted(set(CATEGORIES))
    assert metadata["priority_classes"] == sorted(set(PRIORITIES))
    assert metadata["random_seed"] == 42
    assert metadata["confidence_threshold"] == 0.60

    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.99")
    restored = CalibratedTicketClassifier.load(path, expected_embedding_model="fake")
    assert restored.confidence_threshold == 0.60
    for vector in VECTORS[:5]:
        assert restored.predict(vector) == classifier.predict(vector)

    legacy = joblib.load(path)
    del legacy["metadata"]["C"]
    joblib.dump(legacy, path)
    assert CalibratedTicketClassifier.load(path, "fake").C == 1.0


def test_incompatible_artifact(classifier: CalibratedTicketClassifier, tmp_path: Path) -> None:
    path = tmp_path / "classifier.joblib"
    classifier.save(path)
    with pytest.raises(ValueError, match="embedding_model mismatch"):
        CalibratedTicketClassifier.load(path, expected_embedding_model="other")
    artifact = joblib.load(path)
    artifact["metadata"]["sklearn_version"] = "0.0.0"
    joblib.dump(artifact, path)
    with pytest.raises(ValueError, match="sklearn_version mismatch"):
        CalibratedTicketClassifier.load(path, expected_embedding_model="fake")


def test_reproducibility(classifier: CalibratedTicketClassifier) -> None:
    repeated = train()
    for first, second in zip(
        classifier.predict_proba(VECTORS), repeated.predict_proba(VECTORS), strict=True
    ):
        np.testing.assert_array_equal(first, second)
