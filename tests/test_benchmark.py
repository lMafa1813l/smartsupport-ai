"""Offline checks for single-query search and reporting."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from matplotlib.image import imread

from scripts import benchmark_index as bench


def test_exact_neighbors_and_report(tmp_path: Path) -> None:
    rows, queries = bench.gaussian(200, 8, 20)
    assert len(np.unique(np.vstack((rows, queries)), axis=0)) == 220
    exact, tree = bench.brute_force(rows), bench.kd_tree(rows)
    for query in queries:
        expected = np.argsort(-(rows @ query))[:10]
        np.testing.assert_array_equal(exact(query), expected)
        np.testing.assert_array_equal(tree(query), expected)

    bench.run(tmp_path, 200, 20, [8], 30, synthetic_only=True)
    report = (tmp_path / "BENCHMARK.md").read_text(encoding="utf-8")
    assert "| 8 | NumPy |" in report and "| 8 | KDTree |" in report
    assert imread(tmp_path / "figures/index_benchmark.png").size > 0


def test_ann() -> None:
    pytest.importorskip("hnswlib")
    ann = bench.ann_backend()
    assert ann is not None
    results = bench.compare(*bench.gaussian(200, 8, 20), 30, ann)
    assert results[-1].method == "HNSW"
    assert results[-1].recall is not None and 0.9 <= results[-1].recall <= 1


@pytest.mark.parametrize(
    "clock, status",
    [
        ([0, 2], "build exceeded limit"),
        ([0, 0, 0, 0, 0, 0, 2], "not completed (timeout)"),
    ],
)
def test_time_budget(clock: list[int], status: str) -> None:
    with patch.object(bench, "perf_counter", side_effect=clock):
        result, ids = bench.measure("NumPy", bench.brute_force, *bench.gaussian(200, 8, 1), 1)
    assert result.status == status and result.build_ms == clock[1] * 1000
    assert not ids and result.p50 is None and result.p95 is None
