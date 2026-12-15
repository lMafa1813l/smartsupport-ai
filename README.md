# SmartSupport AI

Proyecto de triaje de tickets de soporte técnico en español e inglés.
El Ticket 1 incluye la configuración y una API mínima con `GET /health`.

## Instalación y ejecución

Desde la raíz del proyecto, con Python 3.11 o posterior y PowerShell,

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
uvicorn smartsupport.api.main:app --reload
```

Abre [GET /health](http://127.0.0.1:8000/health) para consultar el estado y la versión.
La API usa valores locales por defecto. Para cambiarlos, copia `.env.example` a `.env`
o define las variables de entorno correspondientes.

## Verificación

```powershell
ruff check .
ruff format --check .
pytest -m "not slow"
```
