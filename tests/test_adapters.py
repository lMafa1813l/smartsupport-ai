"""Adapter contracts and integration checks."""

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import download_model
from smartsupport.adapters.embedders import FakeEmbedder, FastEmbedEmbedder
from smartsupport.adapters.repository import SqlTicketRepository
from smartsupport.adapters.vector_store import NumpyVectorStore
from smartsupport.data import load_jsonl
from smartsupport.domain.models import Ticket
from smartsupport.domain.ports import Embedder, TicketRepository, VectorStore

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/synthetic/tickets.jsonl"


def test_domain_dependencies() -> None:
    for path in (ROOT / "src/smartsupport/domain").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Import):
                assert all(
                    name.name.split(".")[0] in sys.stdlib_module_names for name in node.names
                )
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level == 1 and node.module == "models"
                else:
                    assert node.module and node.module.split(".")[0] in sys.stdlib_module_names | {
                        "pydantic"
                    }


def test_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    repo: TicketRepository = SqlTicketRepository()
    tickets = sorted(load_jsonl(SOURCE, Ticket)[:3], key=lambda t: t.id)
    assert repo.count() == 0
    assert repo.get_by_id(tickets[0].id) is None
    for ticket in reversed(tickets):
        repo.add(ticket)
    assert repo.count() == 3
    assert repo.get_by_id(tickets[0].id) == tickets[0]
    assert repo.list_tickets(limit=2) == tickets[:2]
    assert repo.list_tickets(limit=2, offset=2) == tickets[2:]
    assert repo.list_tickets(offset=3) == []


def test_seed_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'seed.db').as_posix()}")
    source = tmp_path / SOURCE.relative_to(ROOT)
    source.parent.mkdir(parents=True)
    # A distinct corpus catches scripts that still read from the source checkout.
    source.write_bytes(b"".join(SOURCE.read_bytes().splitlines(keepends=True)[:3]))
    tickets = sorted(load_jsonl(source, Ticket), key=lambda t: t.id)
    for expected in (len(tickets), 0):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/seed_db.py")],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        assert result.stdout.strip() == f"Inserted {expected} tickets"
        repo = SqlTicketRepository()
        assert repo.count() == len(tickets)
        assert repo.list_tickets(limit=len(tickets)) == tickets


def test_runtime_without_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Import from scratch and run the build steps in a synthetic-only directory."""
    source = tmp_path / SOURCE.relative_to(ROOT)
    source.parent.mkdir(parents=True)
    shutil.copyfile(SOURCE, source)
    # A path relative to the scripts would incorrectly look under tooling/data.
    tooling = tmp_path / "tooling"
    shutil.copytree(
        ROOT / "scripts", tooling / "scripts", ignore=shutil.ignore_patterns("__pycache__")
    )
    monkeypatch.setenv("PYTHONPATH", str(tooling), prepend=os.pathsep)
    monkeypatch.setenv("DATABASE_URL", "sqlite:///runtime.db")
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", "artifacts/custom.joblib")
    monkeypatch.setenv("FASTEMBED_LOCAL_FILES_ONLY", "true")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from fastapi.testclient import TestClient
from smartsupport.adapters import embedders
from smartsupport.adapters.repository import SqlTicketRepository
embedders.FastEmbedEmbedder = lambda: embedders.FakeEmbedder(16)
from scripts import seed_db, train
from smartsupport.api.main import app

assert seed_db.seed(SqlTicketRepository()) == 408
train.main()
with TestClient(app) as client:
    assert client.get("/health").status_code == 200
    result = client.post("/tickets/analyze", json={"text": "Cobro duplicado"})
    assert result.status_code == 200 and result.json()["similar_tickets"]
""",
        ],
        cwd=tmp_path,
        check=True,
    )
    assert (tmp_path / "runtime.db").is_file()
    assert (tmp_path / "artifacts/custom.joblib").is_file()
    assert not (tmp_path / "data/eval").exists()


@pytest.mark.parametrize("offline", [True, False])
def test_fastembed_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, offline: bool) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBEDDING_MODEL", "test-model")
    monkeypatch.delenv("FASTEMBED_CACHE_DIR", raising=False)
    monkeypatch.delenv("FASTEMBED_LOCAL_FILES_ONLY", raising=False)
    if offline:
        monkeypatch.setenv("FASTEMBED_CACHE_DIR", str(tmp_path))
        monkeypatch.setenv("FASTEMBED_LOCAL_FILES_ONLY", "true")
    constructor = Mock()
    constructor.return_value.embed.return_value = [np.array([1.0])]
    monkeypatch.setattr("fastembed.TextEmbedding", constructor)
    embedder = FastEmbedEmbedder()
    assert embedder.embed([]) == []
    constructor.assert_not_called()
    assert embedder.embed(["query"]) == [[1.0]]
    constructor.assert_called_once_with(
        model_name="test-model",
        cache_dir=str(tmp_path) if offline else None,
        local_files_only=offline,
    )


def test_download_fails_on_offline_reload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FASTEMBED_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FASTEMBED_LOCAL_FILES_ONLY", "false")
    online = Mock()
    online.embed.return_value = [np.ones(4)]
    constructor = Mock(side_effect=[online, ValueError("missing cache")])
    monkeypatch.setattr("fastembed.TextEmbedding", constructor)
    with pytest.raises(SystemExit, match="offline reload failed.*missing cache"):
        download_model.main()
    calls = constructor.call_args_list
    assert [call.kwargs["local_files_only"] for call in calls] == [False, True]
    assert all(call.kwargs["cache_dir"] == str(tmp_path) for call in calls)


def test_fake_top_k() -> None:
    embedder: Embedder = FakeEmbedder(dimension=8)
    vectors = embedder.embed(["a", "b", "c", "d"])
    assert vectors[0] == FakeEmbedder(8).embed(["a"])[0]
    assert np.shape(vectors) == (4, 8)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)
    store: VectorStore = NumpyVectorStore()
    for key, vector in zip("abcd", vectors, strict=True):
        store.add(key, vector)
    hits = store.search(vectors[0], k=3)
    assert [key for key, _ in hits] == ["a", "d", "c"]
    assert [score for _, score in hits] == pytest.approx([1, 0.41687725, -0.06308832])
    assert all(-1 <= score <= 1 for _, score in hits)


def test_cosine_normalization_and_ties() -> None:
    store = NumpyVectorStore()
    assert store.search([1, 0], 1) == []
    store.add("a", [2, 0])
    store.add("b", [9, 0])
    store.add("c", [-5, 0])
    assert store.search([3, 0], 4) == [("a", 1), ("b", 1), ("c", -1)]
    assert store.search([3, 0], 0) == []
    for invalid in ([0, 0], [1], [np.nan, 1]):
        with pytest.raises(ValueError):
            store.search(invalid, 1)


@pytest.mark.slow
def test_real_cross_lingual_similarity() -> None:
    embedder = FastEmbedEmbedder()
    vectors = np.array(
        embedder.embed(
            [
                "No puedo iniciar sesión después de cambiar mi contraseña",
                "Cannot log in after resetting my password",
                "The monthly invoice includes a duplicate charge for my subscription",
            ]
        )
    )
    assert vectors.shape == (3, 384)
    query, translation, unrelated = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    assert query @ translation > query @ unrelated
