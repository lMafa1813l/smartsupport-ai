# Decisiones de arquitectura

## ADR-001 — Estructura, dependencias y errores

El layout `src/` evita que los tests importen por accidente un paquete desde la raíz.
Elegimos FastEmbed con ONNX frente a PyTorch para reducir el peso de la instalación.
Unificamos los errores en `{"error": {"code": "...", "message": "..."}}` para que
los clientes puedan procesarlos sin depender del formato de cada excepción.

## ADR-002 — Entrenamiento sintético y evaluación curada

Generamos entrenamiento con semilla 42 y reservamos 80 consultas redactadas por separado.
Descartamos dividir al azar las variantes porque compartirían frases entre ambos conjuntos.
Cada síntoma cubre las cuatro prioridades con señales explícitas de impacto para evitar
que la categoría determine la urgencia y poder evaluar ambas tareas por separado.

## ADR-003 — Puertos, inferencia y persistencia

Usamos Protocol para sustituir adaptadores en pruebas sin herencia ni dependencias de infraestructura.
FastEmbed carga ONNX bajo demanda y evita instalar PyTorch para inferencia multilingüe en CPU.
SQLite simplifica la ejecución local y SQLAlchemy aísla el SQL en el repositorio, fuera del dominio.

## ADR-004 — Calibración, casos base y compatibilidad del clasificador

Elegimos `sigmoid` frente a `isotonic` por el riesgo de sobreajuste con pocos datos por pliegue.
`StratifiedGroupKFold` usa el caso base (categoría, idioma y resolución) como grupo.
Así sus variantes quedan juntas tanto en el chequeo interno como al calibrar cada cabeza.
Rechazamos el `.joblib` si cambia el modelo de embeddings o la versión de sklearn.

## ADR-005 — Búsqueda léxica y fusión por rangos

Usamos `BM25Okapi` para códigos exactos y RRF (`k=60`) para combinar posiciones.
Descartamos sumar las puntuaciones de BM25 y coseno porque sus escalas difieren.
El tokenizador elimina marcas tras NFKD en cualquier idioma. El cambio `ñ → n` une `peña` y `pena`.
Sin stemming ni filtro de stopwords, BM25 separa flexiones y conserva palabras comunes en ES y EN.

## ADR-006 — Triaje bajo demanda y reutilización de resoluciones

La carga perezosa mantiene `/health` operativo. Si falta el modelo, solo clasificar devuelve 503.
RRF ordena por posición. Para reutilizar la resolución exigimos que el coseno del primer resultado
híbrido alcance 0,55 (provisional). En otro caso aplicamos el playbook de la categoría.
Los tickets nuevos con `resolution=None` quedan fuera de ambos índices hasta el Ticket 9.

## ADR-007 — Escenarios bilingües y diagnóstico interno

Agrupamos por escenario al separar y calibrar las 36 parejas ES/EN y los 24 casos de un solo idioma.
Solo quitar `lang` de la clave anterior mantendría 96 grupos porque las resoluciones difieren.
Comparamos `C` por macro-F1 de categoría y desempatamos por prioridad. Las sondas OOD quedan fuera.
En `POST /tickets`, omitir el idioma guarda `lang="es"`. El modelo clasifica solo el texto.

## ADR-008 — Parámetros congelados y desempate de RRF

Fijamos `C=1.0` y `CONFIDENCE_THRESHOLD=0.55` por validación interna sintética agrupada (n=78).
El macro-F1 de prioridad deshizo el empate en categoría. Con 0,55 acertamos 28/29 frente a 24/24
con 0,60. Para `suggested_action`, `SIMILARITY_THRESHOLD=0.55` sigue siendo provisional.
RRF desempata por coseno real de toda la unión, incluidos los casos solo BM25. El ID queda al final.

## ADR-009 — Evaluación agrupada y comparación pareada

Separamos la CV por escenario de la prueba curada del modelo final frente a TF-IDF.
El bootstrap pareado conserva la dificultad de cada consulta al estimar la diferencia entre modelos.
Usamos Hit@K, Precision@5 y MRR porque llamar recall a un acierto ocultaría los 68 relevantes.
Reutilizamos vectores y predicciones para evitar repetir inferencia y ajustes en cada remuestreo.

## ADR-010 — Streamlit por HTTP y extras opcionales

Streamlit usa httpx para que FastAPI conserve el control del modelo y la persistencia.
Descartamos importar servicios en la UI. Un test AST detecta esos imports sin ejecutar Streamlit.
El extra `ui` separa Streamlit de CI y `dev` incluye `eval` para probar el informe y sus figuras.
Conservamos httpx en la base para compartirlo entre cliente, pruebas y verificación del build.
