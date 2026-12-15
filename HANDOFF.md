# Estado del proyecto

Ticket 1 completado. El paquete se instala en modo editable. FastAPI expone
`GET /health` y aplica un formato común a errores HTTP, de validación e internos.
La configuración se lee desde el entorno o desde `.env`.

Ticket 2 completado. Hay 408 tickets sintéticos y 80 consultas curadas, con 24 pares
entre idiomas documentados en `data/DATASHEET.md`. Usar `load_jsonl(path, Ticket)`
para entrenamiento y `load_jsonl(path, EvalTicket)` para evaluación desde
`smartsupport.data`. Mantener el conjunto curado fuera del entrenamiento y del índice.

Ticket 3 completado. El dominio contiene los modelos y los tres puertos. El módulo
`smartsupport.data` sigue exportando Ticket y sus tipos. FastEmbed 0.10.0 admite
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensiones).
El índice NumPy vive en memoria. SQLite persiste los tickets, sin guardar vectores.

## Verificación local

En Windows con Python 3.11.4 y el entorno virtual activo, ejecutar

```powershell
ruff check .
ruff format --check .
pytest -m "not slow"
pytest -m slow
python scripts/seed_db.py
```

Pasaron 17 pruebas rápidas y una lenta. La lenta necesita acceso a Hugging Face
en este entorno, incluso con caché. Verifica un ejemplo ES/EN frente a uno de
facturación. La evaluación de recuperación queda para el Ticket 7.

El script usa DATABASE_URL (por defecto `sqlite:///./smartsupport.db`) y conserva
los IDs existentes. En SQLite temporal insertó 408 registros y luego cero.
Para probar salud, ejecutar `uvicorn smartsupport.api.main:app --reload`
y abrir <http://127.0.0.1:8000/health>.

## Siguiente paso

Ticket 4, clasificador calibrado para categoría y prioridad. Quedan pendientes
BM25/RRF (Ticket 5) y los endpoints de tickets (Ticket 6). Sin decisiones abiertas
del Ticket 3. Falta observar GitHub Actions en Ubuntu cuando se publique el repositorio.
