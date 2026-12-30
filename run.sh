#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v uv >/dev/null 2>&1; then
    echo "[ERROR] uv is not installed or not in PATH." >&2
    echo "Install uv: https://docs.astral.sh/uv/getting-started/installation/" >&2
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "[SETUP] Creating virtual environment .venv with uv..."
    uv venv --python 3.13 .venv
fi

STAMP=".venv/.requirements.installed"
if [ ! -f "$STAMP" ] || ! cmp -s requirements.txt "$STAMP"; then
    echo "[SETUP] Installing dependencies with uv..."
    uv pip install --python ".venv/bin/python" -r requirements.txt
    cp requirements.txt "$STAMP"
fi

echo "[RUN] Starting Text Database System..."
exec ".venv/bin/python" main.py "$@"
