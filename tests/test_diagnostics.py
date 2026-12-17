"""Synthetic scenario isolation and diagnostic calculations, without network access."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from scripts import diagnose, train
from smartsupport.adapters.embedders import FakeEmbedder
from smartsupport.data import Ticket, load_jsonl


def test_bilingual_scenarios() -> None:
    tickets = load_jsonl(train.SOURCE, Ticket)
    scenarios: dict[str, set[str]] = defaultdict(set)
    ids = {}
    for ticket in tickets:
        key = train.case_id(ticket)
        ids[ticket.id] = key
        scenarios[key].add(ticket.lang)
    assert len(train.SCENARIOS) == 96
    assert Counter(map(len, scenarios.values())) == {2: 36, 1: 24}
    assert ids["S077"] == ids["S080"] == ids["S111"]  # Double charge, different impacts.
    assert ids["S001"] != ids["S035"]  # Missing SMS and SAML are distinct.
    with pytest.raises(ValueError, match="Unknown synthetic scenario"):
        train.case_id(tickets[0].model_copy(update={"resolution": None}))


def test_scenario_isolation_in_holdout_and_calibration() -> None:
    tickets = load_jsonl(train.SOURCE, Ticket)
    groups = np.asarray([train.case_id(t) for t in tickets])
    fit, val = train.grouped_split(tickets, seed=42)
    assert set(groups[fit]).isdisjoint(groups[val])
    assert len(fit) + len(val) == len(tickets)
    assert len(val) / len(tickets) == pytest.approx(0.2, abs=0.02)
    assert {tickets[i].category for i in val} == {t.category for t in tickets}

    training = [tickets[i] for i in fit]
    vectors = FakeEmbedder(16).embed([t.text for t in training])
    model = train.fit_classifier(training, np.asarray(vectors), C=0.5)
    for head in (model.category_head, model.priority_head):
        assert head.estimator.C == 0.5
        assert len(head.cv) == 5
        for inner, calibration in head.cv:
            assert set(groups[fit[inner]]).isdisjoint(groups[fit[calibration]])


def test_selective_accuracy_and_empty_acceptance(capsys: pytest.CaptureFixture[str]) -> None:
    probabilities = np.array([[0.4, 0.6], [0.7, 0.3], [0.45, 0.55]])
    scores = diagnose.score(["b", "b", "b"], np.array(["a", "b"]), probabilities)
    assert scores.macro_f1 == pytest.approx(0.4)
    diagnose.print_curve(1.0, scores)
    rows = [line.split() for line in capsys.readouterr().out.splitlines()[1:]]
    assert len(rows) == 9
    assert ["0.60", "2", "66.67%", "50.00%", "33.33%"] in rows
    assert ["0.75", "0", "0.00%", "n/a", "100.00%"] in rows


def test_max_cosine_uses_only_reference_neighbors() -> None:
    queries = np.array([[3.0, 4.0], [-1.0, -1.0]])
    reference = np.array([[2.0, 0.0], [0.0, 5.0]])
    assert diagnose.max_cosine(queries, reference) == pytest.approx([0.8, -1 / np.sqrt(2)])


def test_ood_is_optional_and_excluded_from_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    probes = tmp_path / "ood_probes.jsonl"
    monkeypatch.setattr(diagnose, "PROBES", probes)
    tickets = load_jsonl(train.SOURCE, Ticket)
    embedder = FakeEmbedder(16)
    vectors = np.asarray(embedder.embed([t.text for t in tickets]))
    diagnose.report_ood(tickets, vectors, embedder, best=1.0)
    assert "unavailable" in capsys.readouterr().out

    probes.write_text('{"text": "other"}\n', encoding="utf-8")
    diagnose.report_ood(tickets, vectors, embedder, best=3.0)
    report = capsys.readouterr().out
    expected = (vectors @ embedder.embed(["other"])[0]).max()
    assert report.count(f"| {expected:.6f} | other") == 2
    assert "C=1.0 confidence" in report and "C=3.0 confidence" in report
