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
`confidence` queda por debajo de `CONFIDENCE_THRESHOLD` (0,55 por defecto).

El entrenamiento usa solo el texto de `data/synthetic/tickets.jsonl`. El script imprime
la distribución de confianza en un pliegue y luego entrena con los 408 tickets.
El mini-ticket 4b revisó la agrupación. La evaluación curada se reserva para el Ticket 7.

El artefacto local `models/classifier.joblib` se regenera con `scripts/train.py` y Git lo ignora.
Cargar solo artefactos de confianza mediante `CalibratedTicketClassifier.load` con
`expected_embedding_model=Settings().embedding_model`. Deben coincidir el modelo y la versión
de scikit-learn (1.9.1 en la verificación local). Se conservan el umbral y `C`.
Los artefactos anteriores al mini-ticket 4b se cargan con `C=1.0`.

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

El triaje reutiliza el vector de clasificación para recuperar similares. Del primer resultado
híbrido se conserva el coseno calculado durante la fusión y se reutiliza su
resolución si alcanza `SIMILARITY_THRESHOLD` (0,55 provisional). En los demás casos se aplica
el playbook de la categoría. El Ticket 7 mide su frecuencia sin ajustar el umbral.

## Mini-ticket 4b completado

La auditoría detectó 12 escenarios compartidos en el corte anterior, que afectaban a 53 de
los 81 tickets de validación. Las claves del generador agrupan 96 casos en 60 escenarios
(36 pares ES/EN y 24 casos de un idioma). `StratifiedGroupKFold` separa por escenario
el primer pliegue de cinco y los cinco pliegues internos de cada clasificador.
Con semilla 42 quedaron 330 tickets de 48 escenarios para ajuste y 78 de 12 para validación,
sin escenarios compartidos. Los datos sintéticos se regeneran sin cambios.

`python scripts/diagnose.py` usa FastEmbed real y compara `C` en 0,5, 1, 3 y 10 sin guardar
el modelo. En ese único pliegue sintético, 0,5 y 1 empataron en macro-F1 de categoría
(0,580909). Ganó 1 por macro-F1 de prioridad (0,818937). Con `C=1.0`, el umbral 0,55
aceptó 29/78 y acertó 28/29 en categoría. El umbral anterior de 0,60 acertó 24/24.
Estos resultados sirven para elegir parámetros y tienen incertidumbre por el tamaño del corte.

El coseno de validación usa solo los 330 vecinos posibles del ajuste. Tras la comparación,
el diagnóstico vuelve a ajustar con los 408 sintéticos para analizar las 12 sondas OOD.
Su coseno máximo fue 0,438250 y su confianza máxima 0,702247. Las sondas quedan fuera de
la selección. La confianza por sí sola puede aceptar mensajes ajenos al dominio.

## Mini-ticket 6b completado

Congelados `C=1.0` y `CONFIDENCE_THRESHOLD=0.55`. Se regeneró `models/classifier.joblib`
con los 408 sintéticos agrupados por escenario bilingüe y se verificaron ambos metadatos.
RRF desempata por coseno descendente y finalmente por ID ascendente. Reutiliza los cosenos
semánticos y consulta por ID todos los candidatos exclusivos de BM25 antes de recortar a k.

## Ticket 7 completado

`python scripts/evaluate.py` genera [el informe](docs/METRICS.md) y las dos figuras en
`docs/figures/`. Ejecuta cinco pliegues externos con `train.case_id` y calibra dentro
de cada ajuste. Después entrena desde cero con los 408 sintéticos para la evaluación
curada y OOD. No lee ni reemplaza el artefacto de la API. Solo indexa los sintéticos.
Usa una pasada de embeddings por archivo y 1000 remuestreos pareados de predicciones.
Mantener `RANDOM_SEED=42`, `C=1.0` y ambos umbrales en 0.55.

En las 80 consultas curadas, la diferencia de accuracy en categoría frente a TF-IDF
fue +0.2750 (IC 95 % de +0.1250 a +0.4125). Ambos métodos acertaron 43/80 prioridades.
Con confianza ≥ 0.55 el modelo acertó 30/31 categorías aceptadas y derivó 49 a revisión.
El coseno del ganador híbrido llevó 47/80 al playbook. La confianza aceptó 5/12 sondas OOD.
Mantener el conjunto curado fuera de cualquier ajuste futuro. Las sondas son exploratorias.

El commit `54aa635` menciona 20 reescrituras manuales. Su diff registra 18 cambios de
texto sin cambios de etiquetas. Las 12 sondas definitivas se guardaron en `d0f9b4b`.

## Verificación local

En Windows con Python 3.11.4 y el entorno virtual activo, ejecutar

```powershell
ruff check .
ruff format --check .
pytest -m "not slow"
python scripts/evaluate.py
```

En el Ticket 7 pasaron 67 pruebas, incluidas las de datos curados y el control AST del
dominio. Solo se excluyó la prueba lenta ES/EN. `pytest tests/test_evaluate.py` usa
`FakeEmbedder` sin red y escribe en una carpeta temporal. La evaluación real se verificó
con FastEmbed 0.10.0 y acceso a Hugging Face en Windows.

Para reproducir el diagnóstico interno o iniciar la API desde cero, ejecutar

```powershell
python scripts/diagnose.py
python scripts/train.py
python scripts/seed_db.py
uvicorn smartsupport.api.main:app --reload
```

Para probar solo la API sin red ni artefacto entrenado, usar `pytest tests/test_api.py`.

`seed_db.py` usa DATABASE_URL (por defecto `sqlite:///./smartsupport.db`) y conserva
los IDs existentes. En SQLite temporal insertó 408 registros y luego cero.
Abrir <http://127.0.0.1:8000/health> y <http://127.0.0.1:8000/docs> o importar
`docs/postman_collection.json` en Postman. Al crear un ticket se guarda `ticketId`
para la consulta de detalle. La variable `baseUrl` apunta a http://127.0.0.1:8000.

## Ticket 8a completado

La UI ofrece triaje con guardado explícito, comparación de tres rankings y consulta paginada
con detalle. `ui/config.py` lee `API_BASE_URL` (por defecto `http://127.0.0.1:8000`).
Con la API iniciada según los pasos anteriores, abrir otra terminal en la raíz y ejecutar

```powershell
python -m pip install -e ".[ui]"
python -m streamlit run ui/app.py
```

Para reproducir CI en un entorno nuevo, instalar `python -m pip install -e ".[dev]"` y
ejecutar Ruff y pytest como en la verificación local. `dev` incluye `eval` (matplotlib y pandas).
En Windows con Python 3.11.4 pasaron 83 pruebas sin Streamlit ni torch, con una lenta excluida.
`pytest tests/test_ui_contract.py tests/test_ui_client.py` verifica imports por AST y las
seis rutas con MockTransport. La prueba manual con Streamlit AppTest usó HTTP simulado.

## Listo para el Ticket 8b

Preparar Dockerfile, entrypoint.sh y .dockerignore para ejecución sin red y comprobar
la API con httpx desde la base. Durante el build preparar una copia local de MiniLM y verificar
en el contenedor sin red si FastEmbed 0.10 requiere `cache_dir` o `specific_model_path`.
La decisión sigue abierta.
Falta verificar GitHub Actions en Ubuntu. Para v1.1 queda la compuerta OOD, que requiere
datos independientes para diseñar y validar su umbral.
