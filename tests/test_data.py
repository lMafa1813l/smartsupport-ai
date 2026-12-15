"""Corpus integrity and reproducibility checks."""

import json
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import get_args

import pytest

from smartsupport.data import Category, EvalTicket, Priority, Ticket, load_jsonl

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/synthetic/tickets.jsonl"
EVAL = ROOT / "data/eval/hand_curated_test.jsonl"
# One manually matched training example per cross-language query (see DATASHEET).
PAIRS = {
    "E001": "S037",
    "E002": "S002",
    "E003": "S040",
    "E004": "S007",
    "E015": "S105",
    "E016": "S070",
    "E017": "S110",
    "E018": "S073",
    "E029": "S172",
    "E030": "S139",
    "E031": "S178",
    "E032": "S141",
    "E042": "S206",
    "E043": "S239",
    "E044": "S212",
    "E045": "S245",
    "E055": "S308",
    "E056": "S275",
    "E057": "S314",
    "E058": "S278",
    "E068": "S343",
    "E069": "S376",
    "E070": "S345",
    "E071": "S382",
}


def normalize(text: str) -> str:
    """Ignore case, diacritics, spacing and punctuation."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


def test_training_balance_and_impact() -> None:
    tickets = load_jsonl(TRAIN, Ticket)
    assert Counter((t.category, t.lang) for t in tickets) == {
        (category, lang): 34 for category in get_args(Category) for lang in ("es", "en")
    }
    by_case: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for ticket in tickets:
        by_case[ticket.category, ticket.lang, ticket.resolution].add(ticket.priority)
    assert len(by_case) == 96
    assert all(labels == set(get_args(Priority)) for labels in by_case.values())


def test_curated_distribution_and_pairs() -> None:
    tickets = load_jsonl(EVAL, EvalTicket)
    assert len(tickets) == 80
    counts = Counter(t.category for t in tickets)
    assert all(counts[c] in (13, 14) for c in get_args(Category))
    assert Counter(t.lang for t in tickets) == {"es": 40, "en": 40}
    assert {t.priority for t in tickets} == set(get_args(Priority))
    assert {t.id for t in tickets if t.cross_lingual} == set(PAIRS)
    assert len(PAIRS) >= 24
    train = {t.id: t for t in load_jsonl(TRAIN, Ticket)}
    for query in tickets:
        if query.cross_lingual:
            target = train[PAIRS[query.id]]
            assert target.lang != query.lang
            assert target.category == query.category
            assert target.priority == query.priority


def test_unique_records_across_and_within_splits() -> None:
    tickets = [*load_jsonl(TRAIN, Ticket), *load_jsonl(EVAL, EvalTicket)]
    assert len({t.id for t in tickets}) == len(tickets)
    assert len({normalize(t.text) for t in tickets}) == len(tickets)


def phrases(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.casefold())
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def test_no_shared_five_word_phrases() -> None:
    training = {p for t in load_jsonl(TRAIN, Ticket) for p in phrases(t.text)}
    for query in load_jsonl(EVAL, EvalTicket):
        assert training.isdisjoint(phrases(query.text)), query.id


def test_generator_is_reproducible(tmp_path: Path) -> None:
    script = Path("scripts/generate_synthetic.py")
    (tmp_path / script.parent).mkdir()
    shutil.copyfile(ROOT / script, tmp_path / script)
    expected = TRAIN.read_bytes()
    assert b"\r" not in expected
    for _ in range(2):
        subprocess.run([sys.executable, str(script)], cwd=tmp_path, check=True)
        assert (tmp_path / TRAIN.relative_to(ROOT)).read_bytes() == expected


@pytest.mark.parametrize(
    "field,value",
    [
        ("lang", "fr"),
        ("priority", "Urgent"),
        ("category", "Other"),
        ("resolution", " "),
        ("cross_lingual", 1),
    ],
)
def test_invalid_record_reports_line(tmp_path: Path, field: str, value: str | int) -> None:
    ticket = load_jsonl(EVAL, EvalTicket)[0]
    bad = ticket.model_dump()
    bad[field] = value
    path = tmp_path / "invalid.jsonl"
    path.write_text(ticket.model_dump_json() + "\n" + json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid.jsonl:2:"):
        load_jsonl(path, EvalTicket)
