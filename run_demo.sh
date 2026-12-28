#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is not installed. See DEMO_SETUP.md." >&2
  exit 1
fi

echo "Starting MedVLM Presentation Demo on http://127.0.0.1:7860 ..."
exec uv run --frozen python app.py
