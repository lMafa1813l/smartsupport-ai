# SmartSupport AI · Evaluación de triaje y recuperación

Ejecución del 2026-12-16 con `python scripts/evaluate.py` y `seed=42`.
Modelo de embeddings `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
FastEmbed 0.10.0, ONNX Runtime 1.32.0,
scikit-learn 1.9.1 y NumPy 2.4.6.

Se congelaron `C=1.0`, `CONFIDENCE_THRESHOLD=0.55` y
`SIMILARITY_THRESHOLD=0.55` antes de evaluar.
Ningún hiperparámetro, dato ni texto fue modificado tras observar los resultados sobre `hand_curated_test.jsonl`.

| Archivo | n | Uso |
| --- | ---: | --- |
| `data/synthetic/tickets.jsonl` | 408 | CV, ajuste, calibración e índice |
| `data/eval/hand_curated_test.jsonl` | 80 | Prueba final, 24 entre idiomas |
| `data/eval/ood_probes.jsonl` | 12 | Exploración fuera de dominio |

Solo `text` alimenta los modelos y el índice. Se calculan los embeddings una vez por archivo
y se reutilizan en memoria. Las consultas curadas y las sondas quedan fuera del entrenamiento,
la calibración, la selección de parámetros y el índice.

## Validación cruzada agrupada · 408 sintéticos

Cinco pliegues externos por los 60 escenarios semánticos,
estratificados por categoría. Tamaños de validación en orden de pliegue
(78, 82, 84, 80, 84). Cada ajuste recalibra solo con sus grupos de entrenamiento.
Media simple ± desviación estándar poblacional entre pliegues (ddof=0).

| Tarea | Accuracy | macro-F1 |
| --- | ---: | ---: |
| category | 0.6049 ± 0.0284 | 0.5757 ± 0.0240 |
| priority | 0.7995 ± 0.0402 | 0.7946 ± 0.0439 |

## Clasificación final · 80 consultas curadas

El conjunto curado se evalúa con el modelo final entrenado sobre los 408 tickets
sintéticos. No se usa ninguno de los modelos parciales de la CV externa.
`CalibratedTicketClassifier` calibra por separado categoría y prioridad con sigmoid y
cinco pliegues internos agrupados por escenario. La referencia usa `TfidfVectorizer()`
ajustado solo en entrenamiento y una regresión logística por tarea. Ambos métodos usan
`LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)`.

Las métricas incluyen también las consultas derivadas a revisión. Los IC bootstrap del
95 % usan los percentiles 2.5 y 97.5 de 1000 remuestreos con reemplazo de 80 consultas
con semilla 42.
En cada réplica se restan las métricas de las mismas filas para estimar Δ (FastEmbed − TF-IDF).
Se reutilizan las predicciones y se mantienen todas las clases (F1 indefinido vale cero).
Los intervalos reflejan variación entre consultas, sin reentrenar ni ajustar por comparaciones
múltiples. Suponen consultas independientes, lo que puede ser optimista si hay temas comunes.

| Tarea | Métrica | TF-IDF [IC 95 %] | FastEmbed [IC 95 %] | Δ pareada [IC 95 %] |
| --- | --- | ---: | ---: | ---: |
| category | Accuracy | 0.3875 [0.2875, 0.5000] | 0.6625 [0.5625, 0.7625] | 0.2750 [0.1250, 0.4125] |
| category | macro-F1 | 0.3875 [0.2772, 0.4883] | 0.6440 [0.5247, 0.7393] | 0.2565 [0.1074, 0.3890] |
| priority | Accuracy | 0.5375 [0.4250, 0.6500] | 0.5375 [0.4375, 0.6500] | 0.0000 [-0.1375, 0.1375] |
| priority | macro-F1 | 0.5449 [0.4221, 0.6496] | 0.5609 [0.4472, 0.6625] | 0.0160 [-0.1365, 0.1664] |

- category, Accuracy → el intervalo de Δ queda por encima de cero a favor de FastEmbed.
- category, macro-F1 → el intervalo de Δ queda por encima de cero a favor de FastEmbed.
- priority, Accuracy → el intervalo de Δ incluye cero y la diferencia es inconcluyente.
- priority, macro-F1 → el intervalo de Δ incluye cero y la diferencia es inconcluyente.

### F1 por categoría

| Categoría | n | TF-IDF | FastEmbed |
| --- | ---: | ---: | ---: |
| Account Access | 14 | 0.3636 | 0.6087 |
| Billing | 14 | 0.3333 | 0.7368 |
| Bug Report | 13 | 0.3636 | 0.4211 |
| Performance | 13 | 0.2609 | 0.7857 |
| Integration/API | 13 | 0.6400 | 0.6667 |
| Feature Request | 13 | 0.3636 | 0.6452 |

![Matriz de confusión del modelo final](figures/confusion_matrix.png)

### Calibración y abstención de categoría

| Confianza media en aciertos | En errores | Cobertura | Abstención | Precisión selectiva |
| ---: | ---: | ---: | ---: | ---: |
| 0.561246 | 0.409303 | 38.75% | 61.25% | 96.77% |

El máximo de probabilidad calibrada de categoría alcanza 0.55 en
31/80 consultas. Se aciertan 30 de las aceptadas.
La curva describe los umbrales observados sin cambiar el punto de operación.

![Cobertura y precisión selectiva](figures/coverage_accuracy.png)

### Errores de categoría de FastEmbed (27 en total)

Los cinco errores de mayor confianza antes de abstenerse, con desempate por ID.

| ID | Texto | Real | Predicha | Confianza |
| --- | --- | --- | --- | ---: |
| E067 | ¿Existe un ejemplo de payload para crear pedidos con varias líneas? Estoy aprendiendo a usar el endpoint. | Integration/API | Feature Request | 0.6029 |
| E041 | La vista previa está bien, pero al guardar se borra la segunda página. Solo me quedan diez minutos para entregar. | Bug Report | Account Access | 0.5391 |
| E037 | Solo quiero ver los pendientes y aparece archivados. Con una hoja aparte me defiendo. | Bug Report | Feature Request | 0.5242 |
| E033 | Le di UNA vez a confirmar y salieron dos guías con distinto folio. El camión espera y no sé cuál usar. | Bug Report | Billing | 0.5100 |
| E071 | Nos exigen doble visto bueno antes de liberar pagos. No existe esa opción y el regulador ha parado toda la operación hasta que la tengamos. | Feature Request | Billing | 0.4772 |

## Recuperación por categoría

`SearchService.compare` consulta los mismos 408 sintéticos con BM25 (`keyword`),
coseno (`semantic`) y RRF (`hybrid`, constante 60, desempate por coseno real y luego ID).
Se considera relevante cualquier ticket de la categoría real de la consulta.
Hit@K mide la fracción con al menos un relevante entre los primeros K. Precision@5 es
el promedio de la fracción de los cinco puestos ocupada por relevantes. MRR promedia
el inverso del primer rango relevante, con cero si no aparece ninguno.

Hit@K, Precision@5 y MRR@5 usan las listas servidas con `k=5`. Para MRR sin recorte se
vuelve a consultar con `k=408`. Ampliar las dos listas puede cambiar el orden híbrido.
El corte `cross_lingual: true` selecciona consultas con una referencia en el otro idioma.
No exige que el resultado recuperado esté en ese idioma ni que coincida con el par concreto.

| Consultas | Modo | Hit@1 | Hit@3 | Hit@5 | Precision@5 | MRR@5 | MRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global (80) | keyword | 0.2500 | 0.5000 | 0.6625 | 0.2600 | 0.3923 | 0.4266 |
| Global (80) | semantic | 0.6875 | 0.8125 | 0.8500 | 0.5925 | 0.7531 | 0.7680 |
| Global (80) | hybrid | 0.6125 | 0.8125 | 0.8500 | 0.4750 | 0.7060 | 0.6545 |
| Cross-lingual (24) | keyword | 0.1667 | 0.5417 | 0.7500 | 0.3250 | 0.3764 | 0.4010 |
| Cross-lingual (24) | semantic | 0.8333 | 0.8333 | 0.8333 | 0.6750 | 0.8333 | 0.8543 |
| Cross-lingual (24) | hybrid | 0.8333 | 0.8333 | 0.8333 | 0.5333 | 0.8333 | 0.7434 |

## Fuera de dominio (OOD)

| Conjunto | Medida | Media | Mediana | Mínimo | Máximo |
| --- | --- | ---: | ---: | ---: | ---: |
| Curado (80) | Confianza | 0.5100 | 0.5034 | 0.2468 | 0.7954 |
| Curado (80) | Coseno máximo | 0.5472 | 0.5455 | 0.3508 | 0.7230 |
| OOD (12) | Confianza | 0.5061 | 0.5326 | 0.3194 | 0.7022 |
| OOD (12) | Coseno máximo | 0.3616 | 0.3672 | 0.2519 | 0.4382 |

El modelo final aceptaría 5/12 sondas solo por confianza.
La calibración ayuda a ordenar aciertos y errores en dominio, pero no detecta OOD.
El coseno separa parcialmente los grupos. En 6/80 consultas
válidas el valor no supera el máximo observado en OOD. La compuerta OOD queda
planificada para v1.1. Estas sondas exploratorias no permiten estimar prevalencia
ni elegir un umbral.

Sondas ordenadas por confianza de categoría decreciente.

| Texto | Confianza | Coseno máximo |
| --- | ---: | ---: |
| ¿Cómo está el clima en Arequipa este fin de semana? | 0.7022 | 0.3451 |
| Necesito ayuda con mi tarea de estructuras de datos | 0.6772 | 0.3888 |
| Como puedo aprender estrcutura de datos, facil de entender? | 0.6407 | 0.4382 |
| What is the best laptop for programming? | 0.5769 | 0.3660 |
| Como puedo aprender pyhton desde cero? | 0.5696 | 0.3726 |
| Hola, buenas tardes | 0.5342 | 0.4311 |
| Looking for a good recipe for chocolate brownies | 0.5311 | 0.3684 |
| Who won the match last night? | 0.4367 | 0.3171 |
| Estoy pensando cambiar de carrera, que me recomiendas? | 0.3745 | 0.2519 |
| Who are you? | 0.3561 | 0.3043 |
| Holaaaaaaaaaa | 0.3551 | 0.4335 |
| asdfghjkl | 0.3194 | 0.3218 |

## Limitaciones y rigor metodológico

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
- `SIMILARITY_THRESHOLD=0.55` es provisional para `suggested_action`. Se aplica
  al coseno del ganador híbrido, independientemente de la confianza de categoría.
  En el primer pliegue sintético la mediana del coseno máximo fue 0.5754.
  En el curado es 0.5455 y la del ganador es 0.5333.
  El playbook se activa en 47/80 consultas válidas
  (58.75%), una proporción medida sin reajustar el umbral.
  No se verificó la eficacia de las resoluciones propuestas.
- La frontera entre `High` y `Critical` depende del impacto que se infiere del mensaje.
  Es subjetiva y las señales sintéticas de urgencia se repiten.
- Medir «Recall@K» como presencia de un acierto equivale aquí a *hit rate*. Es un criterio
  indulgente con 68 relevantes por clase. El recall estricto dividiría por los 68.
  Faltan IDs de escenario en el curado para evaluar la coincidencia exacta del problema.
