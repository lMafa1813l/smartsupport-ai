# Búsqueda vectorial de 10 vecinos

## Barrido gaussiano

Por dimensión se generaron 10000 filas de índice y 100 consultas independientes
con `default_rng(42)`. Todas las filas y consultas de ambos experimentos se normalizan
en L2 en float32. Para vectores unitarios, $‖u - v‖² = 2(1 - \cos(u, v))$.
Ordenar por distancia euclídea equivale a ordenar por coseno decreciente salvo redondeo
y empates, especialmente en dos dimensiones. SciPy calcula distancias en doble precisión.

| d | Método | Construcción (ms) | p50 (ms) | p95 (ms) | Recall@10 |
|---:|:---|---:|---:|---:|---:|
| 2 | NumPy | 0.0133 | 0.0177 | 0.0236 | 1.0000 |
| 2 | KDTree | 2.3297 | 0.0095 | 0.0124 | 0.9980 |
| 2 | HNSW | 261.1215 | 0.0074 | 0.0090 | 0.9930 |
| 8 | NumPy | 0.0141 | 0.0256 | 0.0295 | 1.0000 |
| 8 | KDTree | 1.5347 | 0.0239 | 0.0390 | 1.0000 |
| 8 | HNSW | 456.7912 | 0.0150 | 0.0167 | 1.0000 |
| 32 | NumPy | 0.2400 | 0.0309 | 0.0357 | 1.0000 |
| 32 | KDTree | 2.9879 | 0.2591 | 0.2856 | 1.0000 |
| 32 | HNSW | 606.3641 | 0.0218 | 0.0242 | 0.9580 |
| 128 | NumPy | 0.7372 | 0.0734 | 0.0988 | 1.0000 |
| 128 | KDTree | 7.2491 | 1.2766 | 1.5785 | 1.0000 |
| 128 | HNSW | 1089.4177 | 0.0390 | 0.0470 | 0.6260 |
| 384 | NumPy | 2.1903 | 0.1969 | 0.2391 | 1.0000 |
| 384 | KDTree | 22.1488 | 4.7883 | 5.6863 | 1.0000 |
| 384 | HNSW | 2468.8178 | 0.0881 | 0.1278 | 0.4170 |

![Latencia mediana por dimensión, eje vertical logarítmico](figures/index_benchmark.png)

Los gaussianos isotrópicos normalizados representan un escenario de peor caso para KDTree.
En alta dimensión las distancias se concentran y las particiones permiten descartar
cada vez menos ramas. Con un presupuesto fijo, HNSW puede perder vecinos casi equidistantes.
Un recall bajo aquí refleja esta geometría y no demuestra un defecto del índice.
No se debe extrapolar directamente a embeddings de texto.

## Referencia con embeddings de los 408 tickets sintéticos

FastEmbed 0.10.0 calculó los vectores de `data/synthetic/tickets.jsonl`
con `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` desde la caché local, sin red.
Una permutación con semilla 42 separó 358 filas de índice y 50 de consulta sin solapamiento.

| d | Método | Construcción (ms) | p50 (ms) | p95 (ms) | Recall@10 |
|---:|:---|---:|---:|---:|---:|
| 384 | NumPy | 0.1162 | 0.0108 | 0.0127 | 1.0000 |
| 384 | KDTree | 0.5202 | 0.0699 | 0.0843 | 1.0000 |
| 384 | HNSW | 14.0965 | 0.0212 | 0.0390 | 1.0000 |

El recall está inflado por construcción. Los 408 tickets son paráfrasis de 96 casos base
(60 escenarios) y pueden aparecer variantes a ambos lados del corte. Esta referencia mide
principalmente latencia a N=358. El recall mide acuerdo con NumPy y no relevancia general.

## Decisión

La búsqueda exacta con NumPy tardó 0.0108 ms de mediana en el corte de 358 filas.
Para unos 408 tickets de 384 dimensiones mantenemos `NumpyVectorStore` por su exactitud
y simplicidad. Evita construir el grafo y ajustar el compromiso entre latencia y recall.
Conviene repetir la medición si crece el corpus o cambia la carga.

## Protocolo y entorno

- Windows-10-10.0.26300-SP0, 13th Gen Intel(R) Core(TM) i7-13700K, Python 3.11.4.
- NumPy 2.4.6, SciPy 1.17.1, hnswlib 0.8.0.
- `threadpoolctl` 3.8.0 aplica `threadpool_limits(limits=1)`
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
- Cada método dispone de 30 s para construir y otros 30 s para consultas
  incluido el calentamiento. Se comprueba al terminar la construcción y tras cada consulta.
  Una llamada nativa puede superar el límite. Se conserva el tiempo real de construcción
  y se descartan series parciales. Sin referencia completa se omite el recall.
