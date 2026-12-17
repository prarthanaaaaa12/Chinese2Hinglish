#!/usr/bin/env zsh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
cd "$SCRIPT_DIR"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
exec "$PYTHON_BIN" -m uvicorn laptop_app.server:app --host 127.0.0.1 --port 8765
