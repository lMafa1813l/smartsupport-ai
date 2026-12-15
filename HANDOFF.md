# Estado del proyecto

Ticket 1 completado. El paquete se instala en modo editable. FastAPI expone
`GET /health` y aplica un formato común a errores HTTP, de validación e internos.
La configuración se lee desde el entorno o desde `.env`.

Ticket 2 completado. Hay 408 tickets sintéticos y 80 consultas curadas, con 24 pares
entre idiomas documentados en `data/DATASHEET.md`. Usar `load_jsonl(path, Ticket)`
para entrenamiento y `load_jsonl(path, EvalTicket)` para evaluación desde
`smartsupport.data`. Mantener el conjunto curado fuera del entrenamiento y del índice.

## Verificación local

En Windows con Python 3.11.4 y el entorno virtual activo pasaron estos comandos.

```powershell
pip install -e ".[dev]"
pip check
python scripts/generate_synthetic.py
ruff check .
ruff format --check .
pytest -m "not slow"
```

Pasaron 12 pruebas. Diez cubren esquema, distribución, pares entre idiomas, duplicados,
frases compartidas y reproducibilidad. Dos cubren salud de la API y formato del 404.
Para probar manualmente, ejecuta
`uvicorn smartsupport.api.main:app --reload` y abre <http://127.0.0.1:8000/health>.

## Siguiente paso

Continuar con el Ticket 3 cuando se defina su alcance. Sin decisiones pendientes
del Ticket 2. Para el Ticket 7 queda medir la recuperación entre idiomas.
Falta observar la primera ejecución de GitHub Actions en Ubuntu
cuando el repositorio tenga remoto en GitHub y se publique el commit.
