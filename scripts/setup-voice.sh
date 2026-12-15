#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
uv sync --frozen --extra voice
.venv/bin/python - <<'PY'
from localdive.vision.voice import MODELS
from localdive.voice.models import ensure_models
for key in MODELS:
    print("Checking", key, flush=True)
    ensure_models([key])
print("Local voice models installed.")
PY
