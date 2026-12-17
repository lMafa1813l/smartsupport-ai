"""Reproduce the frozen evaluation from the repository root with python scripts/evaluate.py."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple, get_args

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from smartsupport.adapters.embedders import FastEmbedEmbedder
from smartsupport.adapters.vector_store import NumpyVectorStore
from smartsupport.config import Settings
from smartsupport.data import Category, EvalTicket, Ticket, load_jsonl
from smartsupport.domain.ports import Embedder
from smartsupport.services.search import SearchMode, SearchService

if __package__:
    from . import diagnose, train
else:
    import diagnose
    import train

CURATED = train.ROOT / "data/eval/hand_curated_test.jsonl"
SEED = 42
C = 1.0
CONFIDENCE_THRESHOLD = 0.55
SIMILARITY_THRESHOLD = 0.55
RESAMPLES = 1000
CATEGORIES = get_args(Category)
Floats = NDArray[np.float64]
Labels = NDArray[np.str_]
Mask = NDArray[np.bool_]


@dataclass(frozen=True)
class Precomputed:
    """Let SearchService look up precomputed vectors without invoking ONNX again."""

    vectors: dict[str, list[float]]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.vectors[text] for text in texts]


def cross_validate(tickets: list[Ticket], vectors: Floats) -> tuple[str, float]:
    """Refit both calibrated heads strictly inside each outer training split."""
    groups = [train.case_id(t) for t in tickets]
    categories = [t.category for t in tickets]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores: dict[str, list[tuple[float, float]]] = {"category": [], "priority": []}
    sizes = []
    folds = list(splitter.split(vectors, categories, groups))
    for fit, val in folds:
        sizes.append(str(len(val)))
        model = train.fit_classifier([tickets[i] for i in fit], vectors[fit], C=C)
        category, priority = model.predict_proba(vectors[val])
        for name, head, probabilities in (
            ("category", model.category_head, category),
            ("priority", model.priority_head, priority),
        ):
            truth = [getattr(tickets[i], name) for i in val]
            result = diagnose.score(truth, head.classes_, probabilities)
            scores[name].append((result.correct.mean(), result.macro_f1))

    lines = [
        f"## Validación cruzada agrupada · {len(tickets)} sintéticos",
        "",
        f"Cinco pliegues externos por los {len(set(groups))} escenarios semánticos,",
        "estratificados por categoría. Tamaños de validación en orden de pliegue",
        f"({', '.join(sizes)}). Cada ajuste recalibra solo con sus grupos de entrenamiento.",
        "Media simple ± desviación estándar poblacional entre pliegues (ddof=0).",
        "",
        "| Tarea | Accuracy | macro-F1 |",
        "| --- | ---: | ---: |",
    ]
    for name, values in scores.items():
        cells = [f"{v.mean():.4f} ± {v.std():.4f}" for v in np.asarray(values).T]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    fit, val = folds[0]
    internal_cosine = np.median(diagnose.max_cosine(vectors[val], vectors[fit]))
    return "\n".join(lines), float(internal_cosine)


def baseline(tickets: list[Ticket], queries: list[EvalTicket]) -> tuple[Labels, Labels]:
    """Fit one vocabulary on training text and a separate logistic model for each task."""
    tfidf = TfidfVectorizer()
    features = tfidf.fit_transform(t.text for t in tickets)
    test = tfidf.transform(q.text for q in queries)

    def predict(labels: list[str]) -> Labels:
        model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
        return model.fit(features, labels).predict(test)

    return predict([t.category for t in tickets]), predict([t.priority for t in tickets])


class Estimate(NamedTuple):
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.4f} [{self.low:.4f}, {self.high:.4f}]"


def bootstrap(
    truth: Labels, reference: Labels, final: Labels
) -> dict[str, tuple[Estimate, Estimate, Estimate]]:
    """Score the original rows and shared bootstrap draws without refitting either model."""
    n = len(truth)
    draws = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
    rows = np.vstack((np.arange(n), draws))
    labels = np.unique(truth)

    def metrics(prediction: Labels) -> tuple[Floats, Floats]:
        accuracy = (truth == prediction)[rows].mean(axis=1)
        # F1 = 2 TP / (actual + predicted). Keep every class even in draws with zero support.
        macro = np.zeros(len(rows))
        for label in labels:
            actual = (truth == label)[rows]
            predicted = (prediction == label)[rows]
            tp = (actual & predicted).sum(axis=1)
            total = actual.sum(axis=1) + predicted.sum(axis=1)
            macro += 2 * tp / np.maximum(total, 1)
        return accuracy, macro / len(labels)

    def summarize(values: Floats) -> Estimate:
        low, high = np.percentile(values[1:], [2.5, 97.5])
        return Estimate(values[0], low, high)

    return {
        metric: (summarize(a), summarize(b), summarize(b - a))
        for metric, a, b in zip(
            ("Accuracy", "macro-F1"), metrics(reference), metrics(final), strict=True
        )
    }


def leakage_warning(model: str, accuracy: float, macro_f1: float) -> str:
    """Warn on either category metric, strictly above the agreed boundary."""
    if max(accuracy, macro_f1) <= 0.97:
        return ""
    warning = f"ALERTA ANTI-FUGA · {model} supera 0.97 en categoría. Revisar posibles fugas."
    print(f"\n*** {warning} ***\n")
    return f"> **{warning}**"


def classification_table(
    truth: tuple[Labels, Labels], reference: tuple[Labels, Labels], final: tuple[Labels, Labels]
) -> str:
    """Compare both tasks and interpret only paired differences."""
    lines = [
        "| Tarea | Métrica | TF-IDF [IC 95 %] | FastEmbed [IC 95 %] | Δ pareada [IC 95 %] |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    notes = []
    for task, y, base, pred in zip(("category", "priority"), truth, reference, final, strict=True):
        estimates = bootstrap(y, base, pred)
        if task == "category":
            for i, name in enumerate(("TF-IDF", "FastEmbed")):
                warning = leakage_warning(
                    name, estimates["Accuracy"][i].value, estimates["macro-F1"][i].value
                )
                if warning:
                    notes.append(warning)
        for metric, (a, b, diff) in estimates.items():
            lines.append(f"| {task} | {metric} | {a} | {b} | {diff} |")
            if diff.low > 0 and diff.value > 0:
                reading = "el intervalo de Δ queda por encima de cero a favor de FastEmbed"
            elif diff.high < 0:
                reading = "el intervalo de Δ queda por debajo de cero"
            else:
                reading = "el intervalo de Δ incluye cero y la diferencia es inconcluyente"
            notes.append(f"- {task}, {metric} → {reading}.")

    lines.extend(["", *notes, "", "### F1 por categoría", ""])
    lines.extend(["| Categoría | n | TF-IDF | FastEmbed |", "| --- | ---: | ---: | ---: |"])
    support = [np.sum(truth[0] == c) for c in CATEGORIES]
    scores = [
        f1_score(truth[0], p, labels=CATEGORIES, average=None, zero_division=0)
        for p in (reference[0], final[0])
    ]
    for label, count, a, b in zip(CATEGORIES, support, *scores, strict=True):
        lines.append(f"| {label} | {count} | {a:.4f} | {b:.4f} |")
    return "\n".join(lines)


class RetrievalMetrics(NamedTuple):
    hit1: float
    hit3: float
    hit5: float
    precision5: float
    mrr: float


def retrieval_metrics(rankings: Sequence[Sequence[bool]]) -> RetrievalMetrics:
    """Average query-level metrics. Empty rankings contribute zero, including to MRR."""
    first = np.array([next((i for i, ok in enumerate(row, 1) if ok), np.inf) for row in rankings])
    return RetrievalMetrics(
        (first <= 1).mean(),
        (first <= 3).mean(),
        (first <= 5).mean(),
        np.mean([sum(row[:5]) / 5 for row in rankings]),
        np.mean(1 / first),
    )


def retrieval(
    tickets: list[Ticket], queries: list[EvalTicket], cache: Precomputed
) -> tuple[str, Floats, Floats]:
    """Measure the served rankings at k=5 and unrestricted MRR separately."""
    store = NumpyVectorStore()
    search = SearchService.from_tickets(tickets, cache, store)
    categories = {t.id: t.category for t in tickets}
    modes = get_args(SearchMode)
    top = {mode: [] for mode in modes}
    full = {mode: [] for mode in modes}
    nearest, winners = [], []
    for q in queries:
        visible = search.compare(q.text, k=5)
        rankings = search.compare(q.text, k=len(tickets))
        for mode in modes:
            top[mode].append([categories[h.ticket_id] == q.category for h in visible[mode]])
            full[mode].append([categories[h.ticket_id] == q.category for h in rankings[mode]])
        nearest.append(visible["semantic"][0].score)
        winners.append(store.cosine(visible["hybrid"][0].ticket_id, cache.vectors[q.text]))

    lines = [
        "| Consultas | Modo | Hit@1 | Hit@3 | Hit@5 | Precision@5 | MRR@5 | MRR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    cross = [i for i, q in enumerate(queries) if q.cross_lingual]
    for name, indices in (("Global", range(len(queries))), ("Cross-lingual", cross)):
        for mode in modes:
            visible_metrics = retrieval_metrics([top[mode][i] for i in indices])
            mrr = retrieval_metrics([full[mode][i] for i in indices]).mrr
            cells = " | ".join(f"{v:.4f}" for v in (*visible_metrics, mrr))
            lines.append(f"| {name} ({len(indices)}) | {mode} | {cells} |")
    return "\n".join(lines), np.asarray(nearest), np.asarray(winners)


def draw_confusion(path: Path, truth: Labels, predicted: Labels) -> None:
    """Plot raw category counts, including abstained queries."""
    counts = confusion_matrix(truth, predicted, labels=CATEGORIES)
    fig, ax = plt.subplots(figsize=(8.4, 6.6), layout="constrained")
    ax.imshow(counts, cmap="Blues", vmin=0, vmax=counts.max(), aspect="auto")
    ticks = range(len(CATEGORIES))
    ax.set_xticks(ticks, CATEGORIES, rotation=24, ha="right", rotation_mode="anchor")
    ax.set_yticks(ticks, CATEGORIES)
    ax.set_xticks(np.arange(len(CATEGORIES) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(CATEGORIES) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, pad=7)
    for (i, j), count in np.ndenumerate(counts):
        color = "white" if count > counts.max() * 0.58 else "#173651" if count else "#8294a6"
        ax.text(
            j,
            i,
            str(count),
            ha="center",
            va="center",
            color=color,
            fontsize=13,
            weight="bold" if i == j else "normal",
        )
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Categoría predicha", labelpad=12)
    ax.set_ylabel("Categoría real", labelpad=12)
    ax.set_title(
        f"FastEmbed · {len(truth)} consultas curadas, antes de abstenerse",
        fontsize=11,
        loc="left",
        pad=14,
        color="#45596b",
    )
    fig.suptitle("Matriz de confusión por categoría", fontsize=17, weight="bold", color="#173651")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def percentage(values: Mask) -> str:
    """Handle a threshold at which no queries are accepted."""
    return f"{values.mean():.2%}" if values.size else "n/a"


def draw_coverage(path: Path, correct: Mask, confidence: Floats) -> None:
    """Sweep distinct observed probabilities, keeping tied examples together."""
    order = np.argsort(-confidence)
    ends = np.r_[np.diff(confidence[order]) != 0, True]
    counts = np.arange(1, len(correct) + 1)[ends]
    coverage = counts / len(correct)
    accuracy = correct[order].cumsum()[ends] / counts
    accepted = confidence >= CONFIDENCE_THRESHOLD

    fig, ax = plt.subplots(figsize=(8.4, 5.3), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(color="#dde5ec", linewidth=0.8)
    ax.spines[:].set_visible(False)
    ax.plot(coverage, accuracy, color="#106982", lw=2, marker="o", ms=3)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.05), xlabel="Cobertura", ylabel="Precisión selectiva")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    if accepted.any():
        x, y = accepted.mean(), correct[accepted].mean()
        ax.vlines(x, 0, y, color="#c74c15", linestyle="--", lw=1.3)
        point = ax.scatter(x, y, s=105, color="#c74c15", edgecolors="white", lw=1.5, zorder=4)
        label = f"Umbral {CONFIDENCE_THRESHOLD}  ·  {x:.1%} cubierto  ·  {y:.1%} de acierto"
        ax.legend([point], [label], loc="lower center", framealpha=1, edgecolor="white")
    else:
        ax.text(0.5, 0.1, f"Umbral {CONFIDENCE_THRESHOLD} sin aceptadas", ha="center")
    ax.set_title(
        f"FastEmbed · Categoría en {len(correct)} consultas curadas",
        fontsize=11,
        loc="left",
        pad=12,
        color="#45596b",
    )
    fig.suptitle("Cobertura y precisión selectiva", fontsize=17, weight="bold", color="#173651")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def error_table(queries: list[EvalTicket], predicted: Labels, confidence: Floats) -> str:
    """Select the five most confident category mistakes before abstention."""
    errors = [i for i, q in enumerate(queries) if q.category != predicted[i]]
    errors.sort(key=lambda i: (-confidence[i], queries[i].id))
    lines = [
        f"### Errores de categoría de FastEmbed ({len(errors)} en total)",
        "",
        "Los cinco errores de mayor confianza antes de abstenerse, con desempate por ID.",
        "",
        "| ID | Texto | Real | Predicha | Confianza |",
        "| --- | --- | --- | --- | ---: |",
    ]
    for i in errors[:5]:
        q = queries[i]
        text = q.text.replace("|", r"\|")
        lines.append(f"| {q.id} | {text} | {q.category} | {predicted[i]} | {confidence[i]:.4f} |")
    return "\n".join(lines)


def ood_report(
    probes: list[str], ood_conf: Floats, ood_cos: Floats, confidence: Floats, nearest: Floats
) -> str:
    """Compare category confidence and nearest synthetic cosine without fitting a gate."""
    lines = [
        "| Conjunto | Medida | Media | Mediana | Mínimo | Máximo |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, conf, cosine in (("Curado", confidence, nearest), ("OOD", ood_conf, ood_cos)):
        for label, v in (("Confianza", conf), ("Coseno máximo", cosine)):
            lines.append(
                f"| {name} ({len(v)}) | {label} | {v.mean():.4f} | "
                f"{np.median(v):.4f} | {v.min():.4f} | {v.max():.4f} |"
            )
    accepted = (ood_conf >= CONFIDENCE_THRESHOLD).sum()
    overlap = (nearest <= ood_cos.max()).sum()
    lines.extend(
        [
            "",
            f"El modelo final aceptaría {accepted}/{len(probes)} sondas solo por confianza.",
            "La calibración ayuda a ordenar aciertos y errores en dominio, pero no detecta OOD.",
            f"El coseno separa parcialmente los grupos. En {overlap}/{len(nearest)} consultas",
            "válidas el valor no supera el máximo observado en OOD. La compuerta OOD queda",
            "planificada para v1.1. Estas sondas exploratorias no permiten estimar prevalencia",
            "ni elegir un umbral.",
            "",
            "Sondas ordenadas por confianza de categoría decreciente.",
            "",
            "| Texto | Confianza | Coseno máximo |",
            "| --- | ---: | ---: |",
        ]
    )
    for i in np.argsort(-ood_conf, kind="stable"):
        text = probes[i].replace("|", r"\|")
        lines.append(f"| {text} | {ood_conf[i]:.4f} | {ood_cos[i]:.4f} |")
    return "\n".join(lines)


def protocol(model_name: str, n: int, m: int, cross: int, p: int) -> str:
    """Identify the fixed inputs and the software used to reproduce this run."""
    return f"""# SmartSupport AI · Evaluación de triaje y recuperación

Ejecución del {date.today().isoformat()} con `python scripts/evaluate.py` y `seed={SEED}`.
Modelo de embeddings `{model_name}`.
FastEmbed {version("fastembed")}, ONNX Runtime {version("onnxruntime")},
scikit-learn {version("scikit-learn")} y NumPy {np.__version__}.

Se congelaron `C={C}`, `CONFIDENCE_THRESHOLD={CONFIDENCE_THRESHOLD}` y
`SIMILARITY_THRESHOLD={SIMILARITY_THRESHOLD}` antes de evaluar.
Ningún hiperparámetro, dato ni texto fue modificado tras observar los resultados \
sobre `hand_curated_test.jsonl`.

| Archivo | n | Uso |
| --- | ---: | --- |
| `data/synthetic/tickets.jsonl` | {n} | CV, ajuste, calibración e índice |
| `data/eval/hand_curated_test.jsonl` | {m} | Prueba final, {cross} entre idiomas |
| `data/eval/ood_probes.jsonl` | {p} | Exploración fuera de dominio |

Solo `text` alimenta los modelos y el índice. Se calculan los embeddings una vez por archivo
y se reutilizan en memoria. Las consultas curadas y las sondas quedan fuera del entrenamiento,
la calibración, la selección de parámetros y el índice."""


def final_classification(n: int, m: int, comparison: str) -> str:
    """Document the final fit and uncertainty separately from the outer CV."""
    return f"""## Clasificación final · {m} consultas curadas

El conjunto curado se evalúa con el modelo final entrenado sobre los {n} tickets
sintéticos. No se usa ninguno de los modelos parciales de la CV externa.
`CalibratedTicketClassifier` calibra por separado categoría y prioridad con sigmoid y
cinco pliegues internos agrupados por escenario. La referencia usa `TfidfVectorizer()`
ajustado solo en entrenamiento y una regresión logística por tarea. Ambos métodos usan
`LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)`.

Las métricas incluyen también las consultas derivadas a revisión. Los IC bootstrap del
95 % usan los percentiles 2.5 y 97.5 de {RESAMPLES} remuestreos con reemplazo de {m} consultas
con semilla {SEED}.
En cada réplica se restan las métricas de las mismas filas para estimar Δ (FastEmbed − TF-IDF).
Se reutilizan las predicciones y se mantienen todas las clases (F1 indefinido vale cero).
Los intervalos reflejan variación entre consultas, sin reentrenar ni ajustar por comparaciones
múltiples. Suponen consultas independientes, lo que puede ser optimista si hay temas comunes.

{comparison}

![Matriz de confusión del modelo final](figures/confusion_matrix.png)"""


def calibration(correct: Mask, confidence: Floats) -> str:
    """Report selective performance at the single frozen operating point."""
    accepted = confidence >= CONFIDENCE_THRESHOLD
    ok = diagnose.mean(confidence[correct])
    err = diagnose.mean(confidence[~correct])
    selective = percentage(correct[accepted])
    return f"""### Calibración y abstención de categoría

| Confianza media en aciertos | En errores | Cobertura | Abstención | Precisión selectiva |
| ---: | ---: | ---: | ---: | ---: |
| {ok} | {err} | {percentage(accepted)} | {percentage(~accepted)} | {selective} |

El máximo de probabilidad calibrada de categoría alcanza {CONFIDENCE_THRESHOLD} en
{accepted.sum()}/{len(correct)} consultas. Se aciertan {correct[accepted].sum()} de las aceptadas.
La curva describe los umbrales observados sin cambiar el punto de operación.

![Cobertura y precisión selectiva](figures/coverage_accuracy.png)"""


def retrieval_protocol(n: int) -> str:
    """Distinguish the API list depth from the unrestricted MRR run."""
    return f"""## Recuperación por categoría

`SearchService.compare` consulta los mismos {n} sintéticos con BM25 (`keyword`),
coseno (`semantic`) y RRF (`hybrid`, constante 60, desempate por coseno real y luego ID).
Se considera relevante cualquier ticket de la categoría real de la consulta.
Hit@K mide la fracción con al menos un relevante entre los primeros K. Precision@5 es
el promedio de la fracción de los cinco puestos ocupada por relevantes. MRR promedia
el inverso del primer rango relevante, con cero si no aparece ninguno.

Hit@K, Precision@5 y MRR@5 usan las listas servidas con `k=5`. Para MRR sin recorte se
vuelve a consultar con `k={n}`. Ampliar las dos listas puede cambiar el orden híbrido.
El corte `cross_lingual: true` selecciona consultas con una referencia en el otro idioma.
No exige que el resultado recuperado esté en ese idioma ni que coincida con el par concreto."""


def limitations(internal_cosine: float, nearest: Floats, winners: Floats) -> str:
    """Contrast the diagnostic holdout with the actual hybrid action rule."""
    playbook = winners < SIMILARITY_THRESHOLD
    return f"""## Limitaciones y rigor metodológico

- Los 408 sintéticos provienen de 96 casos base y solo 60 escenarios semánticos
  (36 pares ES/EN y 24 monolingües). El primer pliegue ya se usó en la selección interna.
  La CV describe estabilidad en esos datos y no es una segunda prueba independiente.
- Según la [ficha de datos](../data/DATASHEET.md), las 80 consultas se redactaron una a una
  fuera del generador y carecen de anotación independiente. Ambos conjuntos ficticios
  comparten parcialmente la fuente. El autor hizo reescrituras manuales antes de evaluar.
  El mensaje de `54aa635` menciona 20 y el diff muestra 18 textos distintos sin cambios
  de etiquetas. Los controles de copia literal no excluyen paráfrasis ni sesgos comunes.
- En el primer corte por caso e idioma, 12 escenarios se filtraron entre ajuste y validación
  (53 de 81 ejemplos afectados). Ahora `train.case_id` mantiene juntas traducciones y
  variantes tanto en la CV externa como en la calibración.
- `SIMILARITY_THRESHOLD={SIMILARITY_THRESHOLD}` es provisional para `suggested_action`. Se aplica
  al coseno del ganador híbrido, independientemente de la confianza de categoría.
  En el primer pliegue sintético la mediana del coseno máximo fue {internal_cosine:.4f}.
  En el curado es {np.median(nearest):.4f} y la del ganador es {np.median(winners):.4f}.
  El playbook se activa en {playbook.sum()}/{len(winners)} consultas válidas
  ({percentage(playbook)}), una proporción medida sin reajustar el umbral.
  No se verificó la eficacia de las resoluciones propuestas.
- La frontera entre `High` y `Critical` depende del impacto que se infiere del mensaje.
  Es subjetiva y las señales sintéticas de urgencia se repiten.
- Medir «Recall@K» como presencia de un acierto equivale aquí a *hit rate*. Es un criterio
  indulgente con 68 relevantes por clase. El recall estricto dividiría por los 68.
  Faltan IDs de escenario en el curado para evaluar la coincidencia exacta del problema."""


def run_evaluation(embedder: Embedder, output: Path) -> None:
    """Use each text once for embedding and keep all held-out rows out of fit and index."""
    settings = Settings()
    if (settings.random_seed, settings.confidence_threshold, settings.similarity_threshold) != (
        SEED,
        CONFIDENCE_THRESHOLD,
        SIMILARITY_THRESHOLD,
    ):
        raise ValueError("Frozen evaluation requires RANDOM_SEED=42 and both thresholds at 0.55")
    model_name = (
        settings.embedding_model
        if isinstance(embedder, FastEmbedEmbedder)
        else type(embedder).__name__
    )
    tickets = load_jsonl(train.SOURCE, Ticket)
    queries = load_jsonl(CURATED, EvalTicket)
    probes = [
        json.loads(line)["text"]
        for line in diagnose.PROBES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    print(f"Embedding {len(tickets)} + {len(queries)} + {len(probes)} texts with {model_name}")
    cache = Precomputed({})
    for batch in ([t.text for t in tickets], [q.text for q in queries], probes):
        cache.vectors.update(zip(batch, embedder.embed(batch), strict=True))
    vectors = np.asarray(cache.embed([t.text for t in tickets]))
    test = np.asarray(cache.embed([q.text for q in queries]))
    ood = np.asarray(cache.embed(probes))

    cv, internal_cosine = cross_validate(tickets, vectors)
    model = train.fit_classifier(tickets, vectors, C=C)
    category, priority = model.predict_proba(test)
    predicted = model.category_head.classes_[category.argmax(axis=1)]
    predicted_priority = model.priority_head.classes_[priority.argmax(axis=1)]
    truth = np.asarray([q.category for q in queries])
    comparison = classification_table(
        (truth, np.asarray([q.priority for q in queries])),
        baseline(tickets, queries),
        (predicted, predicted_priority),
    )
    confidence = category.max(axis=1)
    correct = predicted == truth
    rankings, nearest, winners = retrieval(tickets, queries, cache)
    ood_category, _ = model.predict_proba(ood)
    ood_results = ood_report(
        probes, ood_category.max(axis=1), diagnose.max_cosine(ood, vectors), confidence, nearest
    )
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    draw_confusion(figures / "confusion_matrix.png", truth, predicted)
    draw_coverage(figures / "coverage_accuracy.png", correct, confidence)

    n, m = len(tickets), len(queries)
    sections = [
        protocol(model_name, n, m, sum(q.cross_lingual for q in queries), len(probes)),
        cv,
        final_classification(n, m, comparison),
        calibration(correct, confidence),
        error_table(queries, predicted, confidence),
        retrieval_protocol(n),
        rankings,
        "## Fuera de dominio (OOD)",
        ood_results,
        limitations(internal_cosine, nearest, winners),
    ]
    path = output / "METRICS.md"
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8", newline="\n")
    print(f"Report: {path}")


if __name__ == "__main__":
    run_evaluation(FastEmbedEmbedder(), train.ROOT / "docs")
