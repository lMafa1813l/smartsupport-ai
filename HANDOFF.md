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

Ticket 5 completado. `SearchService.from_tickets(tickets, embedder, vector_store)` construye
ambos índices con el texto de los mismos tickets de entrenamiento o del repositorio inyectado.
Usar un almacén vectorial vacío. El servicio no abre archivos y rechaza objetos `EvalTicket`
antes de generar vectores. `search(query, mode="hybrid", k=5)` admite `keyword`, `semantic`
e `hybrid`. `compare(query, k=5)` devuelve los tres rankings. RRF fusiona los primeros `k`
de cada lista con constante 60.
Cada resultado incluye ID, puntuación, rango desde 1 y las posiciones de origen cuando aplican.

Ticket 6 completado. FastAPI carga cada recurso al primer uso por proceso. Salud y documentación
funcionan sin base ni modelo. Las consultas de lectura y búsqueda funcionan sin clasificador.
Si falta `CLASSIFIER_MODEL_PATH` (por defecto `models/classifier.joblib`), ambos POST devuelven
503 e indican ejecutar `python scripts/train.py`. Ese script escribe en la ruta predeterminada.
Los errores comparten el contrato `{"error": {"code": "...", "message": "..."}}`.

- `POST /tickets/analyze` recibe `text` y no persiste. El límite de `MAX_TICKET_TEXT_LENGTH`
  es 2000 por defecto. La categoría, la prioridad, la confianza y la revisión salen del modelo.
- `POST /tickets` admite además `lang` (`es` por defecto o `en`). Analiza antes de insertar
  y devuelve 201 con `ticket` y `analysis`. El ID es un UUID y la resolución queda en NULL.
  El repositorio migra la restricción anterior de SQLite en una transacción (SQLite 3.35+).
- `GET /tickets?limit=20&offset=0` lista por ID y `GET /tickets/{id}` devuelve el detalle.
- `GET /search?q=504&mode=hybrid&k=5` y `GET /search/compare?q=504&k=5` comparten los índices.
  Se construyen una vez con los tickets resueltos de la base. Sembrar antes de la primera
  búsqueda o análisis. Tras cambiar los datos resueltos, reiniciar el proceso hasta el Ticket 9.

El triaje reutiliza el vector de clasificación para recuperar similares. El primer resultado
híbrido puede quedar fuera del top 5 semántico. Se obtiene su coseno por ID y se reutiliza su
resolución si alcanza `SIMILARITY_THRESHOLD` (0,55 provisional). En los demás casos se aplica
el playbook de la categoría. Queda pendiente validar este umbral con datos internos.

## Verificación local

En Windows con Python 3.11.4 y el entorno virtual activo, ejecutar

```powershell
ruff check .
ruff format --check .
pytest -m "not slow"
python scripts/train.py
python scripts/seed_db.py
uvicorn smartsupport.api.main:app --reload
```

En el Ticket 6 pasaron las 50 pruebas rápidas, incluidas las 15 de API, las ocho de búsqueda,
las de integridad de datos y la de aislamiento AST del dominio. Solo se excluyó la prueba
lenta ES/EN (`pytest -m slow`), que pasó en el Ticket 3. Para probar solo la API sin red ni
artefacto entrenado, usar `pytest tests/test_api.py`.
FastEmbed necesitó acceso a Hugging Face para el entrenamiento real en Windows.

`seed_db.py` usa DATABASE_URL (por defecto `sqlite:///./smartsupport.db`) y conserva
los IDs existentes. En SQLite temporal insertó 408 registros y luego cero.
Abrir <http://127.0.0.1:8000/health> y <http://127.0.0.1:8000/docs> o importar
`docs/postman_collection.json` en Postman. Al crear un ticket se guarda `ticketId`
para la consulta de detalle. La variable `baseUrl` apunta a http://127.0.0.1:8000.

## Siguiente paso

Sigue el mini-ticket 4b antes de la evaluación final (Ticket 7).
Falta observar GitHub Actions en Ubuntu cuando se publique el repositorio.

## Pendientes antes/en Ticket 7 (mini-ticket 4b)

1. Imprimir `accuracy` y `macro-F1` en la validación interna agrupada para interpretar
   la confianza media de 0.54 sobre los 81 tickets sintéticos de validación del Ticket 4.
2. Revisar si agrupar por `(category, lang, resolution)` separa pares ES/EN del mismo caso base.
   Agrupar sin `lang` o documentar la limitación.
3. Elegir el umbral de abstención mediante la curva de cobertura frente a precisión en la
   validación interna agrupada. Nunca usar `hand_curated_test.jsonl` para elegirlo.
4. Evaluar un ajuste de la regularización `C` en la validación interna agrupada si el modelo
   resulta subconfiado.
5. Reescribir a mano unos 20 ejemplos de `data/eval/hand_curated_test.jsonl` antes de generar
   las métricas finales.

## Ticket 8

Riesgo abierto para el Ticket 8. Durante el `docker build`, verificar que FastEmbed 0.10
pueda cargar MiniLM sin red desde una copia local con `cache_dir` o `specific_model_path`.
Queda por decidir qué opción usar tras esa prueba.
