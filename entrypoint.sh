#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

cleanup() {
    local status=$?
    trap - INT TERM EXIT
    if [ -n "${STREAMLIT_PID:-}" ]; then
        kill "$STREAMLIT_PID" 2>/dev/null || true
    fi
    if [ -n "${UVICORN_PID:-}" ]; then
        kill "$UVICORN_PID" 2>/dev/null || true
    fi
    wait || true
    exit "$status"
}
trap cleanup INT TERM EXIT

# A mounted directory can hide the artifacts generated during the build.
python - <<'PY'
from pathlib import Path
import subprocess
import sys

from sqlalchemy.engine import make_url
from smartsupport.config import Settings

settings = Settings()
url = make_url(settings.database_url)
if url.get_backend_name() == "sqlite" and url.database not in (None, "", ":memory:"):
    database = Path(url.database)
    if not database.is_file():
        database.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "scripts/seed_db.py"], check=True)
if not settings.classifier_model_path.is_file():
    subprocess.run([sys.executable, "scripts/train.py"], check=True)
PY

uvicorn smartsupport.api.main:app --host 127.0.0.1 --port 8000 &
UVICORN_PID=$!

for attempt in {1..60}; do
    if ! kill -0 "$UVICORN_PID" 2>/dev/null; then
        echo "Uvicorn exited before /health was ready" >&2
        exit 1
    fi
    if python -c '
from urllib.request import urlopen
with urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
    raise SystemExit(0 if response.status == 200 else 1)
' 2>/dev/null; then
        break
    fi
    if [ "$attempt" -eq 60 ]; then
        echo "Timed out waiting for /health" >&2
        exit 1
    fi
    sleep 1
done

if ! python -c '
import json
from urllib.request import Request, urlopen
request = Request(
    "http://127.0.0.1:8000/tickets/analyze",
    data=json.dumps({"text": "No puedo iniciar sesión"}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urlopen(request, timeout=180) as response:
    raise SystemExit(0 if response.status == 200 else 1)
'; then
    echo "Warm-up failed: POST /tickets/analyze did not return HTTP 200" >&2
    exit 1
fi

python -m streamlit run ui/app.py --server.address 0.0.0.0 --server.port "${PORT:-7860}" \
    --server.headless true --client.toolbarMode minimal &
STREAMLIT_PID=$!

EXIT_CODE=0
wait -n "$UVICORN_PID" "$STREAMLIT_PID" || EXIT_CODE=$?
if [ "$EXIT_CODE" -eq 0 ]; then
    EXIT_CODE=1
fi
exit "$EXIT_CODE"
