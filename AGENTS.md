# AGENTS.md — SmartSupport AI

## Qué es este proyecto
Sistema de triaje de tickets de soporte técnico: clasifica categoría y prioridad con confianza calibrada,
busca tickets resueltos similares (BM25 + semántica + RRF, ES/EN) y sugiere una acción.
Es un proyecto de portafolio: prioriza rigor, medición honesta y claridad sobre cantidad de features.

## Stack (no agregar dependencias pesadas sin justificarlo en docs/DECISIONS.md)
- Python 3.11, FastAPI, Pydantic v2, SQLAlchemy 2.x (SQLite por defecto, `DATABASE_URL` configurable)
- Embeddings: `fastembed` (ONNX) con `paraphrase-multilingual-MiniLM-L12-v2`. PROHIBIDO instalar `torch` o `sentence-transformers`.
- ML: scikit-learn (LogisticRegression + CalibratedClassifierCV sigmoid), `rank-bm25`, NumPy
- UI: Streamlit (consume SOLO la API por HTTP con httpx; nunca importa código de `smartsupport`)
- Calidad: pytest, ruff, GitHub Actions
- FUERA de alcance: microservicios, RBAC, APIs de IA de pago, entrenamiento de modelos grandes, Jenkins/Sonar en vivo.

## Estructura
```
src/smartsupport/
  domain/        # modelos y puertos (Protocol): Embedder, VectorStore, TicketRepository, Classifier
  adapters/      # FastEmbedEmbedder, FakeEmbedder, SqlTicketRepository, NumpyVectorStore
  ml/            # clasificador calibrado, bm25, rrf, metrics
  api/           # app FastAPI, routers, schemas, errores, dependencias
  config.py      # pydantic-settings (variables de entorno)
data/            # synthetic/ y eval/ (con DATASHEET.md)
scripts/         # generate_synthetic.py, evaluate.py, benchmark_index.py
ui/              # app Streamlit
tests/
docs/            # DECISIONS.md (mini-ADRs), METRICS.md
HANDOFF.md       # estado actual y próximos pasos
```

## Reglas de arquitectura
1. `domain/` no importa nada de `adapters/`, `api/` ni librerías de ML/DB. Solo tipos estándar y Pydantic.
2. La lógica de negocio depende de puertos (Protocol), nunca de implementaciones concretas.
3. Los routers de FastAPI son delgados: validan, llaman a un servicio, devuelven schemas.
4. `confidence` SIEMPRE sale de probabilidades calibradas del modelo. Prohibido hardcodear o inventar valores.
5. Los tests unitarios usan `FakeEmbedder` (determinista, sin red). El embedder real solo en tests con `@pytest.mark.slow`.
6. Toda configuración va por variables de entorno vía `config.py`. Cero secretos en el repo.
7. Semillas fijas (seed=42) en todo lo aleatorio para reproducibilidad.

## Comandos
```
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -m "not slow"
uvicorn smartsupport.api.main:app --reload
python scripts/evaluate.py
```

## Flujo obligatorio por ticket
1. Implementa SOLO lo que pide el ticket. Nada de adelantar trabajo de otros tickets.
2. Ejecuta `ruff check .` y `pytest -m "not slow"`; deben pasar antes de commitear.
3. Añade una entrada de 3–4 líneas en `docs/DECISIONS.md` (decisión, alternativa descartada, por qué).
4. Actualiza `HANDOFF.md`: qué está hecho, qué falta, comandos para probar, decisiones pendientes.
5. Un commit por ticket con mensaje convencional (`feat:`, `test:`, `docs:`, `chore:`).
6. En tu respuesta final resume: archivos tocados, resultado de tests, y 3 líneas explicando el "porqué" de las decisiones clave (el autor debe poder defenderlas en entrevista).

## Convenciones
- Type hints en todo, docstrings cortos, funciones pequeñas. Línea máx. 100.
- Errores de API con formato único: `{"error": {"code": "...", "message": "..."}}`.
- Los datos son sintéticos o curados a mano: documentarlo siempre en `data/DATASHEET.md`. Nunca presentar métricas sin indicar sobre qué conjunto se midieron.

## Orden de recorte si falta tiempo
Proteger: embeddings + clasificador calibrado + búsqueda híbrida + API + tests + CI + evaluate.py.
Recortar primero: API key, `PATCH` de feedback, UI sofisticada.