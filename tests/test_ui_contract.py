"""Check the UI source without importing Streamlit."""

import ast
from pathlib import Path

import pytest

UI = Path(__file__).resolve().parents[1] / "ui"
FORBIDDEN = {"smartsupport", "adapters", "domain", "ml", "services", "api"}


def forbidden_imports(tree: ast.Module) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""] + [alias.name for alias in node.names]
        else:
            continue
        if any(FORBIDDEN.intersection(name.split(".")) for name in modules):
            lines.append(node.lineno)
    return lines


def test_ui_is_http_only() -> None:
    sources = sorted(UI.rglob("*.py"))
    assert UI / "app.py" in sources
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        assert not forbidden_imports(tree), path


@pytest.mark.parametrize(
    "source",
    [
        "import os, smartsupport as backend",
        "from smartsupport.config import Settings",
        "from .. import smartsupport as backend",
        "from .adapters import FakeEmbedder",
        "from ..domain.models import Ticket",
        "import ml.bm25",
        "from . import services",
        "def f(): import api.main",
    ],
)
def test_rejects_backend_imports(source: str) -> None:
    assert forbidden_imports(ast.parse(source)) == [1]
