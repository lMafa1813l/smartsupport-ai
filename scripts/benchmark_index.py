"""Benchmark single-query vector search from the repository root."""

import argparse
import platform
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.spatial import KDTree
from threadpoolctl import threadpool_limits

from smartsupport.adapters.embedders import FastEmbedEmbedder
from smartsupport.config import Settings
from smartsupport.data import SYNTHETIC_TICKETS, Ticket, load_jsonl

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SEED = 42
K = 10
Vectors = NDArray[np.float32]
Neighbors = NDArray[np.intp]
Search = Callable[[Vectors], Neighbors]
Builder = Callable[[Vectors], Search]


def normalize(rows: Vectors) -> Vectors:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def gaussian(n: int, d: int, count: int) -> tuple[Vectors, Vectors]:
    rng = np.random.default_rng(SEED)
    rows = normalize(rng.standard_normal((n + count, d), dtype=np.float32))
    return rows[:n], rows[n:]


def corpus(settings: Settings) -> tuple[Vectors, Vectors]:
    tickets = load_jsonl(SYNTHETIC_TICKETS, Ticket)
    vectors = FastEmbedEmbedder(settings).embed([ticket.text for ticket in tickets])
    rows = normalize(np.asarray(vectors, dtype=np.float32))
    if rows.shape != (408, 384):
        raise ValueError("Expected 408 tickets with 384-dimensional embeddings")
    order = np.random.default_rng(SEED).permutation(len(rows))
    return rows[order[:358]], rows[order[358:]]


def brute_force(rows: Vectors) -> Search:
    matrix = rows.copy()

    def search(query: Vectors) -> Neighbors:
        scores = matrix @ query
        ids = np.argpartition(scores, -K)[-K:]
        return ids[np.argsort(-scores[ids])]

    return search


def kd_tree(rows: Vectors) -> Search:
    tree = KDTree(rows, leafsize=10)
    return lambda query: tree.query(query, k=K, workers=1)[1]


def ann_backend() -> Builder | None:
    try:
        import hnswlib
    except ImportError:
        return None

    def build(rows: Vectors) -> Search:
        index = hnswlib.Index(space="cosine", dim=rows.shape[1])
        index.init_index(max_elements=len(rows), M=16, ef_construction=200, random_seed=SEED)
        index.set_num_threads(1)
        index.add_items(rows, num_threads=1)
        index.set_ef(64)
        return lambda query: index.knn_query(query, k=K, num_threads=1)[0][0]

    return build


@dataclass
class Result:
    d: int
    method: str
    build_ms: float
    status: str = ""
    p50: float | None = None
    p95: float | None = None
    recall: float | None = None


def measure(
    method: str, build: Builder, rows: Vectors, queries: Vectors, limit: float
) -> tuple[Result, list[Neighbors]]:
    """Apply separate wall-clock budgets to build and queries including warm-up."""
    with threadpool_limits(limits=1):
        start = perf_counter()
        search = build(rows)
        elapsed = perf_counter() - start
        result = Result(rows.shape[1], method, elapsed * 1000)
        if elapsed > limit:
            result.status = "build exceeded limit"
            return result, []

        deadline = perf_counter() + limit
        times = []
        predictions = []
        warmup = min(5, len(queries))
        for i, query in enumerate(chain(queries[:warmup], queries)):
            start = perf_counter()
            ids = search(query)
            end = perf_counter()
            if end > deadline:
                result.status = "not completed (timeout)"
                return result, []
            if i >= warmup:
                times.append((end - start) * 1000)
                predictions.append(ids)
        result.p50, result.p95 = np.percentile(times, [50, 95])
        return result, predictions


def compare(rows: Vectors, queries: Vectors, limit: float, ann: Builder | None) -> list[Result]:
    methods: dict[str, Builder] = {"NumPy": brute_force, "KDTree": kd_tree}
    if ann:
        methods["HNSW"] = ann
    results = []
    truth = []
    for name, build in methods.items():
        result, ids = measure(name, build, rows, queries, limit)
        if name == "NumPy":
            truth = ids
        if truth and ids:
            hits = sum(len(set(a).intersection(b)) for a, b in zip(truth, ids, strict=True))
            result.recall = hits / (len(queries) * K)
        results.append(result)
    return results


def plot(results: list[Result], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for name, marker, color in zip(
        ("NumPy", "KDTree", "HNSW"), ("o", "s", "^"), ("#006896", "#c54c19", "#00816b")
    ):
        series = [r for r in results if r.method == name]
        if series:
            ax.plot(
                [str(r.d) for r in series],
                [r.p50 for r in series],
                marker=marker,
                color=color,
                label=name,
                linewidth=2,
            )
    if any(r.p50 is not None for r in results):
        ax.set_yscale("log")
    ax.set(
        xlabel="Dimensión",
        ylabel="Latencia p50 por consulta (ms)",
        title="Búsqueda de 10 vecinos en vectores gaussianos unitarios",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def table(results: list[Result]) -> str:
    lines = [
        "| d | Método | Construcción (ms) | p50 (ms) | p95 (ms) | Recall@10 |",
        "|---:|:---|---:|---:|---:|---:|",
    ]
    for r in results:
        metrics = " | ".join("—" if x is None else f"{x:.4f}" for x in (r.p50, r.p95, r.recall))
        if r.status:
            metrics = f"{r.status} | — | —"
        lines.append(f"| {r.d} | {r.method} | {r.build_ms:.4f} | {metrics} |")
    return "\n".join(lines)


def cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def run(
    output: Path, n: int, count: int, dimensions: list[int], limit: float, synthetic_only: bool
) -> None:
    ann = ann_backend()
    synthetic = [
        result for d in dimensions for result in compare(*gaussian(n, d, count), limit, ann)
    ]
    reference = ""
    if not synthetic_only:
        settings = Settings(fastembed_local_files_only=True)
        real = compare(*corpus(settings), limit, ann)
        reference = f"""
## Referencia con embeddings de los 408 tickets sintéticos

FastEmbed {version("fastembed")} calculó los vectores de `data/synthetic/tickets.jsonl`
con `{settings.embedding_model}` desde la caché local, sin red.
Una permutación con semilla 42 separó 358 filas de índice y 50 de consulta sin solapamiento.

{table(real)}

El recall está inflado por construcción. Los 408 tickets son paráfrasis de 96 casos base
(60 escenarios) y pueden aparecer variantes a ambos lados del corte. Esta referencia mide
principalmente latencia a N=358. El recall mide acuerdo con NumPy y no relevancia general.
"""
        numpy = real[0]
        if numpy.p50 is not None:
            reference += f"""
## Decisión

La búsqueda exacta con NumPy tardó {numpy.p50:.4f} ms de mediana en el corte de 358 filas.
Para unos 408 tickets de 384 dimensiones mantenemos `NumpyVectorStore` por su exactitud
y simplicidad. Evita construir el grafo y ajustar el compromiso entre latencia y recall.
Conviene repetir la medición si crece el corpus o cambia la carga.
"""
    plot(synthetic, output / "figures/index_benchmark.png")
    backend = f"hnswlib {version('hnswlib')}" if ann else "HNSW omitido (instalar .[bench])"
    report = f"""# Búsqueda vectorial de 10 vecinos

## Barrido gaussiano

Por dimensión se generaron {n} filas de índice y {count} consultas independientes
con `default_rng(42)`. Todas las filas y consultas de ambos experimentos se normalizan
en L2 en float32. Para vectores unitarios, $‖u - v‖² = 2(1 - \\cos(u, v))$.
Ordenar por distancia euclídea equivale a ordenar por coseno decreciente salvo redondeo
y empates, especialmente en dos dimensiones. SciPy calcula distancias en doble precisión.

{table(synthetic)}

![Latencia mediana por dimensión, eje vertical logarítmico](figures/index_benchmark.png)

Los gaussianos isotrópicos normalizados representan un escenario de peor caso para KDTree.
En alta dimensión las distancias se concentran y las particiones permiten descartar
cada vez menos ramas. Con un presupuesto fijo, HNSW puede perder vecinos casi equidistantes.
Un recall bajo aquí refleja esta geometría y no demuestra un defecto del índice.
No se debe extrapolar directamente a embeddings de texto.
{reference}
## Protocolo y entorno

- {platform.platform()}, {cpu_name()}, Python {platform.python_version()}.
- NumPy {np.__version__}, SciPy {scipy.__version__}, {backend}.
- `threadpoolctl` {version("threadpoolctl")} aplica `threadpool_limits(limits=1)`
  alrededor de cada construcción, calentamiento y medición. KDTree usa `workers=1`.
  HNSW fija `set_num_threads(1)` y `num_threads=1` al insertar y consultar.
- NumPy copia la matriz contigua una vez y usa producto matriz-vector, `argpartition`
  y ordenación de diez candidatos. Es una comparación de algoritmos. El adaptador de
  producción apila vectores float64 y ordena todos los resultados en cada consulta.
  Los tiempos excluyen embeddings, API y esa preparación por solicitud.
- SciPy KDTree usa el motor compilado, distancia euclídea exacta y hojas de tamaño 10.
  HNSW usa coseno, semilla 42, M=16 (conectividad), ef_construction=200 (candidatos
  durante construcción) y ef_search=64 (candidatos durante búsqueda).
- Tras calentar con hasta cinco consultas, se mide cada búsqueda individual con
  `perf_counter`. p50 y p95 son percentiles de una pasada. Recall@10 es la fracción
  media de IDs del top 10 de NumPy recuperados, sin considerar el orden.
- Cada método dispone de {limit:g} s para construir y otros {limit:g} s para consultas
  incluido el calentamiento. Se comprueba al terminar la construcción y tras cada consulta.
  Una llamada nativa puede superar el límite. Se conserva el tiempo real de construcción
  y se descartan series parciales. Sin referencia completa se omite el recall.
"""
    (output / "BENCHMARK.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[2, 8, 32, 128, 384])
    parser.add_argument("--limit", type=float, default=30)
    parser.add_argument("--output", type=Path, default=Path("docs"))
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    if args.n < K or min(args.dimensions) < 1 or args.queries < 1 or args.limit <= 0:
        parser.error("Require n >= 10 and positive dimensions, queries and limit")
    run(args.output, args.n, args.queries, args.dimensions, args.limit, args.synthetic_only)


if __name__ == "__main__":
    main()
