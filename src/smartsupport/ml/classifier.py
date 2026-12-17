"""Independent sigmoid calibration for ticket category and priority."""

from collections import Counter
from collections.abc import Sequence
from math import isfinite
from pathlib import Path
from typing import Self

import joblib
import numpy as np
import sklearn
from numpy.typing import ArrayLike, NDArray
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from smartsupport.config import Settings
from smartsupport.domain.models import Category, Priority
from smartsupport.domain.ports import Classification


class CalibratedTicketClassifier:
    """Fit two heads on the same embeddings and abstain on category confidence."""

    def __init__(
        self,
        *,
        embedding_model: str | None = None,
        seed: int | None = None,
        confidence_threshold: float | None = None,
        cv: int = 5,
        C: float = 1.0,
    ) -> None:
        settings = Settings()
        self.embedding_model = (
            embedding_model if embedding_model is not None else settings.embedding_model
        )
        self.random_seed = seed if seed is not None else settings.random_seed
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else settings.confidence_threshold
        )
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if not isinstance(cv, int) or cv < 2:
            raise ValueError("cv must be an integer of at least 2")
        self.cv = cv
        if not isfinite(C) or C <= 0:
            raise ValueError("C must be positive and finite")
        self.C = C

    def _fit_head(
        self, embeddings: ArrayLike, labels: Sequence[str], groups: Sequence[str] | None
    ) -> CalibratedClassifierCV:
        counts = Counter(labels)
        if len(counts) < 2 or min(counts.values()) < self.cv:
            raise ValueError(
                f"cv={self.cv} requires at least two classes and {self.cv} examples per class"
            )

        cv: int | list[tuple[NDArray[np.intp], NDArray[np.intp]]] = self.cv
        if groups is not None:
            splitter = StratifiedGroupKFold(
                n_splits=self.cv, shuffle=True, random_state=self.random_seed
            )
            cv = list(splitter.split(embeddings, labels, groups))
            y = np.asarray(labels)
            for train, calibration in cv:
                if set(y[train]) != counts.keys() or set(y[calibration]) != counts.keys():
                    raise ValueError(
                        f"cv={self.cv} must preserve every class in each grouped split"
                    )

        return CalibratedClassifierCV(
            estimator=LogisticRegression(
                C=self.C, max_iter=1000, class_weight="balanced", random_state=self.random_seed
            ),
            method="sigmoid",
            cv=cv,
        ).fit(embeddings, labels)

    def fit(
        self,
        embeddings: ArrayLike,
        categories: Sequence[Category],
        priorities: Sequence[Priority],
        *,
        groups: Sequence[str] | None = None,
    ) -> Self:
        """Stratify each head by its own labels, keeping case variants together."""
        category = self._fit_head(embeddings, categories, groups)
        priority = self._fit_head(embeddings, priorities, groups)
        self.category_head, self.priority_head = category, priority
        return self

    def predict_proba(
        self, embeddings: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return category and priority probabilities in each head's classes_ order."""
        return (
            self.category_head.predict_proba(embeddings),
            self.priority_head.predict_proba(embeddings),
        )

    def needs_human_review(self, confidence: float) -> bool:
        """Accept category confidence exactly at the configured threshold."""
        return confidence < self.confidence_threshold

    def predict(self, embedding: Sequence[float]) -> Classification:
        """Use only the calibrated category maximum for human review."""
        category, priority = self.predict_proba([embedding])
        confidence = float(category[0].max())
        return Classification(
            category=self.category_head.classes_[category[0].argmax()],
            confidence=confidence,
            priority=self.priority_head.classes_[priority[0].argmax()],
            priority_confidence=float(priority[0].max()),
            needs_human_review=self.needs_human_review(confidence),
        )

    def save(self, path: str | Path) -> None:
        """Persist both fitted heads and the settings needed for inference."""
        metadata = {
            "embedding_model": self.embedding_model,
            "embedding_dim": self.category_head.n_features_in_,
            "sklearn_version": sklearn.__version__,
            "category_classes": self.category_head.classes_.tolist(),
            "priority_classes": self.priority_head.classes_.tolist(),
            "random_seed": self.random_seed,
            "confidence_threshold": self.confidence_threshold,
            "cv": self.cv,
            "C": self.C,
        }
        joblib.dump(
            {"metadata": metadata, "category": self.category_head, "priority": self.priority_head},
            path,
        )

    @classmethod
    def load(cls, path: str | Path, expected_embedding_model: str) -> Self:
        """Load a trusted artifact only if the embedding model and sklearn match."""
        artifact = joblib.load(path)
        metadata = artifact["metadata"]
        for key, expected in (
            ("embedding_model", expected_embedding_model),
            ("sklearn_version", sklearn.__version__),
        ):
            if metadata.get(key) != expected:
                raise ValueError(
                    f"{key} mismatch: expected {expected!r}, got {metadata.get(key)!r}"
                )

        classifier = cls(
            embedding_model=expected_embedding_model,
            seed=metadata["random_seed"],
            confidence_threshold=metadata["confidence_threshold"],
            cv=metadata["cv"],
            C=metadata.get("C", 1.0),
        )
        classifier.category_head = artifact["category"]
        classifier.priority_head = artifact["priority"]
        return classifier
