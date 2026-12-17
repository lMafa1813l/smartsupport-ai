# Datos de SmartSupport AI

Los datos son ficticios, redactados para este proyecto sin tickets de clientes
ni fuentes externas. Las resoluciones son acciones propuestas para un producto imaginario.
No hay evidencia de que hayan resuelto incidentes reales.

## Distribución de los archivos versionados

| Categoría | Entrenamiento ES | EN | Evaluación ES | EN |
| --- | ---: | ---: | ---: | ---: |
| Account Access | 34 | 34 | 7 | 7 |
| Billing | 34 | 34 | 7 | 7 |
| Bug Report | 34 | 34 | 7 | 6 |
| Performance | 34 | 34 | 6 | 7 |
| Integration/API | 34 | 34 | 7 | 6 |
| Feature Request | 34 | 34 | 6 | 7 |
| Total | 204 | 204 | 40 | 40 |

| Conjunto | Low | Medium | High | Critical | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| synthetic/tickets.jsonl | 102 | 102 | 102 | 102 | 408 |
| eval/hand_curated_test.jsonl | 19 | 26 | 23 | 12 | 80 |

En ambos archivos de la tabla, cada línea UTF-8 con final LF contiene un objeto con `id` único,
mensaje `text`, idioma dominante `lang`, etiquetas `category` y `priority` y acción `resolution`.
Solo evaluación incluye el booleano `cross_lingual`. Usar `text` como consulta.
Excluir identificadores, resoluciones y etiquetas de las entradas del clasificador.

## Construcción del entrenamiento

Ejecutar `python scripts/generate_synthetic.py` desde la raíz con Python 3.11 y el paquete
instalado. Un generador local con semilla 42 elige contexto, orden, detalle opcional y señal
de impacto. En un 10 % de intentos borra una letra si encuentra una palabra apta.
Baraja los registros después de asignar los identificadores.

Por categoría e idioma hay ocho síntomas con acciones específicas. Cada uno aparece con
las cuatro prioridades. Los dos últimos reciben una variante adicional con prioridades
rotativas para llegar a 34. El impacto expresado determina la etiqueta de cada variante.

- Low indica una preferencia o duda sin urgencia.
- Medium indica demora tolerable, plazo flexible o solución provisional.
- High indica bloqueo parcial o un compromiso inminente en riesgo.
- Critical indica interrupción general o pérdidas inmediatas de toda la operación.

### Escenarios para validación interna

Las 96 entradas de `CASES` del generador representan 60 escenarios. En cada categoría,
los dos primeros síntomas de cada idioma son distintos y los seis restantes se corresponden.
Las claves explícitas agrupan 36 pares ES/EN y dejan 24 escenarios de un solo idioma.
Se agrupan también variantes afines, como los fallos del enlace para restablecer la clave,
aunque los detalles difieran. Esta equivalencia se revisó manualmente.
La combinación de categoría y resolución permite recuperar la clave sin cambiar el JSONL.
La clave solo interviene en la separación de los pliegues.

## Sondas fuera de dominio

`eval/ood_probes.jsonl` contiene 12 textos curados a mano sin etiquetas, entre ellos
saludos, preguntas ajenas a soporte y texto sin sentido. Cada línea tiene solo `text`.
`scripts/diagnose.py` mide confianza y coseno frente a los 408 sintéticos tras comparar
los candidatos. Se excluyen del ajuste, la calibración, la selección de parámetros y el índice.
Son ejemplos exploratorios y no estiman la frecuencia de consultas fuera de dominio.

## Evaluación reservada

Se redactaron 80 consultas una a una fuera del generador. Incluyen jerga, cambios de
idioma y síntomas ambiguos. La categoría refleja la petición principal. Por ejemplo,
E027 trata un rechazo bancario aunque menciona un botón. Reservar este archivo para
evaluación y excluirlo del ajuste, calibración, selección de parámetros e índice de búsqueda.

Las 24 consultas marcadas cubren 12 por dirección. Cada par identifica un ejemplo de
referencia con el mismo problema, categoría y prioridad en el otro idioma. Se reservó
el síntoma específico para ese idioma en entrenamiento. Puede haber otros resultados
pertinentes. Una marca falsa solo indica que no se designó un par.

| Categoría | Pares de consulta y referencia |
| --- | --- |
| Account Access | E001 → S037, E002 → S002, E003 → S040, E004 → S007 |
| Billing | E015 → S105, E016 → S070, E017 → S110, E018 → S073 |
| Bug Report | E029 → S172, E030 → S139, E031 → S178, E032 → S141 |
| Performance | E042 → S206, E043 → S239, E044 → S212, E045 → S245 |
| Integration/API | E055 → S308, E056 → S275, E057 → S314, E058 → S278 |
| Feature Request | E068 → S343, E069 → S376, E070 → S345, E071 → S382 |

## Controles y límites

`pytest tests/test_data.py` valida esquemas, conteos, parejas y regeneración byte a byte.
Se comprueban IDs y textos únicos tras normalizar con NFKD, plegar mayúsculas y conservar
solo caracteres alfanuméricos. También se buscan secuencias comunes de cinco palabras
entre conjuntos. Estos controles detectan copia literal, pero no toda paráfrasis.
La equivalencia semántica de las parejas se revisa por contenido.

Los 408 mensajes reutilizan 96 casos base. Un corte aleatorio interno podría sobreestimar
la generalización. Las pistas de urgencia se repiten y algunas combinaciones son poco
frecuentes, como una petición de función con impacto crítico. Las frecuencias son de diseño.
La evaluación es pequeña y carece de anotación independiente. No permite estimar la
distribución real de incidencias ni garantizar rendimiento en producción.
