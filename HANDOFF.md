# Estado del proyecto

Ticket 1 completado. El paquete se instala en modo editable. FastAPI expone
`GET /health` y aplica un formato común a errores HTTP, de validación e internos.
La configuración se lee desde el entorno o desde `.env`.

## Verificación local

En Windows con Python 3.11.4 y el entorno virtual activo pasaron estos comandos.

```powershell
pip install -e ".[dev]"
pip check
ruff check .
ruff format --check .
pytest -m "not slow"
```

Dos pruebas pasaron con TestClient. Cubren el estado y la versión de la API y
el cuerpo de un error 404. Para probar manualmente, ejecuta
`uvicorn smartsupport.api.main:app --reload` y abre <http://127.0.0.1:8000/health>.

## Siguiente paso

Continuar con el Ticket 2 cuando se defina su alcance. Sin decisiones pendientes
del Ticket 1. Falta observar la primera ejecución de GitHub Actions en Ubuntu
cuando el repositorio tenga remoto en GitHub y se publique el commit.
