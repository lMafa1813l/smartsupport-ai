FROM python:3.11-slim

RUN useradd -u 1000 -d /app -s /bin/bash appuser \
    && mkdir -p /app/models /app/data /app/.cache/fastembed \
    && chown -R 1000:1000 /app
WORKDIR /app

COPY --chown=1000:1000 pyproject.toml README.md ./
COPY --chown=1000:1000 src/ ./src/
RUN pip install --no-cache-dir ".[ui]" \
    && python -c "import httpx, importlib.util as u; assert u.find_spec('torch') is None"

COPY --chown=1000:1000 scripts/ ./scripts/
COPY --chown=1000:1000 data/synthetic/ ./data/synthetic/
COPY --chown=1000:1000 ui/ ./ui/
COPY --chown=1000:1000 entrypoint.sh ./
RUN chmod +x /app/entrypoint.sh

ENV HOME=/app \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    FASTEMBED_CACHE_DIR=/app/.cache/fastembed
USER 1000
RUN python scripts/download_model.py

ENV FASTEMBED_LOCAL_FILES_ONLY=true \
    HF_HUB_OFFLINE=1
RUN --network=none python scripts/seed_db.py
RUN --network=none python scripts/train.py
RUN ls -la /app/models /app/data /app/smartsupport.db

RUN --network=none python - <<'PY'
from pathlib import Path
import joblib
import sklearn
import smartsupport
from fastapi.testclient import TestClient
from smartsupport.api.main import app
from smartsupport.config import Settings
from smartsupport.services.triage import TriageResult

assert "site-packages" in Path(smartsupport.__file__).parts
settings = Settings()
meta = joblib.load(settings.classifier_model_path)["metadata"]
assert meta["embedding_model"] == settings.embedding_model and meta["embedding_dim"] == 384
assert meta["sklearn_version"] == sklearn.__version__ and meta["C"] == 1.0
assert meta["confidence_threshold"] == settings.confidence_threshold
with TestClient(app) as client:
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    result = client.post("/tickets/analyze", json={"text": "No puedo iniciar sesión"})
    assert result.status_code == 200, result.text
    analysis = TriageResult.model_validate(result.json())
    assert analysis.similar_tickets and analysis.suggested_action
print("Offline smoke OK", smartsupport.__file__, meta)
PY

EXPOSE 7860
CMD ["./entrypoint.sh"]
