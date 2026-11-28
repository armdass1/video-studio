#!/usr/bin/env bash
# Start Video Studio at http://127.0.0.1:8000 (first run installs everything into .venv).
set -euo pipefail
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "Please install FFmpeg first (see README)."; exit 1; }
command -v espeak-ng >/dev/null || echo "Note: espeak-ng is not installed; free offline voices need it (see README)."
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
exec .venv/bin/uvicorn app.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
