# Estado del proyecto

Ticket 1 completado. El paquete se instala en modo editable. FastAPI expone
`GET /health` y aplica un formato común a errores HTTP, de validación e internos.
La configuración se lee desde el entorno o desde `.env`.

Ticket 2 completado. Hay 408 tickets sintéticos y 80 consultas curadas, con 24 pares
entre idiomas documentados en `data/DATASHEET.md`. Usar `load_jsonl(path, Ticket)`
para entrenamiento y `load_jsonl(path, EvalTicket)` para evaluación desde
`smartsupport.data`. Mantener el conjunto curado fuera del entrenamiento y del índice.

Ticket 3 completado. Se añadieron los modelos y los primeros tres puertos. El módulo
`smartsupport.data` sigue exportando Ticket y sus tipos. FastEmbed 0.10.0 admite
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensiones).
El índice NumPy vive en memoria. SQLite persiste los tickets, sin guardar vectores.

Ticket 4 completado. `CalibratedTicketClassifier` implementa el puerto `Classifier` y calibra
categoría y prioridad por separado con `sigmoid` y cinco pliegues.
`predict(embedding)` devuelve las dos etiquetas, `confidence`
de categoría, `priority_confidence` y `needs_human_review`. Se deriva a revisión cuando
`confidence` queda por debajo de `CONFIDENCE_THRESHOLD` (0,60 por defecto).

El entrenamiento usa solo el texto de `data/synthetic/tickets.jsonl`. La clave
(categoría, idioma, resolución) identifica 96 casos base. Con semilla 42, el chequeo
interno usó 327 tickets para ajuste y 81 para sanidad, sin casos compartidos.
El script imprime la distribución de confianza y luego entrena con los 408 tickets.
La evaluación en el conjunto curado se reserva para el Ticket 7.

El artefacto local `models/classifier.joblib` se regenera con `scripts/train.py` y Git lo ignora.
Cargar solo artefactos de confianza mediante `CalibratedTicketClassifier.load` con
`expected_embedding_model=Settings().embedding_model`. Deben coincidir el modelo y la versión
de scikit-learn (1.9.1 en la verificación local). Se conserva el umbral guardado.

## Verificación local

En Windows con Python 3.11.4 y el entorno virtual activo, ejecutar

```powershell
ruff check .
ruff format --check .
pytest -m "not slow" `
    --deselect=tests/test_data.py::test_curated_distribution_and_pairs `
    --deselect=tests/test_data.py::test_unique_records_across_and_within_splits `
    --deselect=tests/test_data.py::test_no_shared_five_word_phrases `
    --deselect=tests/test_data.py::test_invalid_record_reports_line
python scripts/train.py
python scripts/seed_db.py
```

En el Ticket 4 pasaron 19 pruebas rápidas, incluidas las 10 del clasificador y el test
AST del dominio. Se excluyeron ocho casos de prueba que abren el conjunto reservado
y una prueba lenta. Las exclusiones solo afectan a este comando. En el Ticket 7, ejecutar
`pytest -m "not slow"` sin exclusiones. La prueba ES/EN (`pytest -m slow`) pasó en el Ticket 3.
FastEmbed necesitó acceso a Hugging Face para el entrenamiento real en Windows.

`seed_db.py` usa DATABASE_URL (por defecto `sqlite:///./smartsupport.db`) y conserva
los IDs existentes. En SQLite temporal insertó 408 registros y luego cero.
Para probar salud, ejecutar `uvicorn smartsupport.api.main:app --reload`
y abrir <http://127.0.0.1:8000/health>.

## Siguiente paso

Ticket 5, búsqueda híbrida con BM25/RRF. Quedan pendientes los endpoints de tickets
(Ticket 6) y la evaluación final (Ticket 7). Falta observar GitHub Actions en Ubuntu
cuando se publique el repositorio.

Riesgo abierto para el Ticket 8. Durante el `docker build`, verificar que FastEmbed 0.10
pueda cargar MiniLM sin red desde una copia local con `cache_dir` o `specific_model_path`.
Queda por decidir qué opción usar tras esa prueba.
