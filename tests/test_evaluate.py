"""Exercise the evaluation protocol without network access or trained artifacts."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from matplotlib.image import imread
from sklearn.metrics import f1_score

from scripts import evaluate, train
from smartsupport.adapters.embedders import FakeEmbedder
from smartsupport.data import Ticket, load_jsonl


def test_evaluation_smoke(tmp_path: Path) -> None:
    embedder = FakeEmbedder(dimension=16)
    with (
        patch.object(embedder, "embed", wraps=embedder.embed) as embed,
        patch.object(train, "fit_classifier", wraps=train.fit_classifier) as fit,
    ):
        evaluate.run_evaluation(embedder, tmp_path)

    batches = [call.args[0] for call in embed.call_args_list]
    assert list(map(len, batches)) == [408, 80, 12]
    assert len({text for batch in batches for text in batch}) == 500
    tickets = load_jsonl(train.SOURCE, Ticket)
    assert fit.call_count == 6
    assert fit.call_args_list[-1].args[0] == tickets
    training_ids = {t.id for t in tickets}
    held_out = []
    for call in fit.call_args_list[:-1]:
        subset = call.args[0]
        ids = {t.id for t in subset}
        assert ids < training_ids
        groups = {train.case_id(t) for t in subset}
        excluded = [t for t in tickets if t.id not in ids]
        assert groups.isdisjoint(train.case_id(t) for t in excluded)
        held_out.extend(t.id for t in excluded)
    assert sorted(held_out) == sorted(training_ids)

    report = (tmp_path / "METRICS.md").read_text(encoding="utf-8")
    for fragment in (
        "FakeEmbedder",
        "60 escenarios",
        "Δ pareada",
        "Cross-lingual (24)",
        "OOD (12)",
    ):
        assert fragment in report
    for name in ("confusion_matrix.png", "coverage_accuracy.png"):
        assert f"(figures/{name})" in report
        image = imread(tmp_path / "figures" / name)
        assert image.ndim == 3 and image.std() > 0


@pytest.mark.parametrize(
    "accuracy,macro_f1,warn",
    [(0.97, 0.97, False), (0.97001, 0.65, True), (0.6, 0.98, True)],
)
def test_leakage_warning(
    accuracy: float, macro_f1: float, warn: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    note = evaluate.leakage_warning("FastEmbed", accuracy, macro_f1)
    console = capsys.readouterr().out
    assert ("ALERTA ANTI-FUGA" in note) == warn
    assert ("ALERTA ANTI-FUGA" in console) == warn


def test_retrieval_metrics_include_misses_and_ranks_beyond_five() -> None:
    rankings = [
        [True, False, True, False, False, True],
        [False, False, True],
        [False] * 4 + [True],
        [False] * 5 + [True],
        [],
    ]
    scores = evaluate.retrieval_metrics(rankings)
    assert scores.hit1 == pytest.approx(1 / 5)
    assert scores.hit3 == pytest.approx(2 / 5)
    assert scores.hit5 == pytest.approx(3 / 5)
    assert scores.precision5 == pytest.approx(4 / 25)
    assert scores.mrr == pytest.approx((1 + 1 / 3 + 1 / 5 + 1 / 6) / 5)


def test_bootstrap_is_paired_and_reproducible() -> None:
    truth = np.array(list("aaaabbbccd"))
    reference = np.array(list("aababbaacd"))
    final = np.array(list("aaaacbbcca"))
    result = evaluate.bootstrap(truth, reference, final)
    assert result == evaluate.bootstrap(truth, reference, final)
    rows = np.random.default_rng(42).integers(len(truth), size=(1000, len(truth)))
    paired = (truth == final)[rows].mean(axis=1) - (truth == reference)[rows].mean(axis=1)
    assert result["Accuracy"][2][1:] == pytest.approx(np.percentile(paired, [2.5, 97.5]))
    for estimate, predicted in zip(result["macro-F1"][:2], (reference, final), strict=True):
        assert estimate.value == pytest.approx(f1_score(truth, predicted, average="macro"))
    identical = evaluate.bootstrap(truth, final, final)
    for _, _, diff in identical.values():
        assert diff == (0, 0, 0)
