#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR="$ROOT_DIR/venv"
REQ_FILE="$ROOT_DIR/requirements.txt"

if [ ! -f "$REQ_FILE" ]; then
    echo "Error: requirements.txt not found at $REQ_FILE" >&2
    exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in $VENV_DIR..."
    if command -v uv >/dev/null 2>&1; then
        uv venv --python 3.14 "$VENV_DIR" || uv venv "$VENV_DIR"
    elif command -v python3.14 >/dev/null 2>&1; then
        python3.14 -m venv "$VENV_DIR"
    else
        python3 -m venv "$VENV_DIR"
    fi
else
    echo "Using existing virtual environment at $VENV_DIR"
fi

echo "Installing dependencies from requirements.txt..."
if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_DIR/bin/python" -r "$REQ_FILE"
else
    "$VENV_DIR/bin/python" -m pip install --upgrade pip
    "$VENV_DIR/bin/pip" install -r "$REQ_FILE"
fi

if [ -d "$ROOT_DIR/.git" ] && [ -d "$ROOT_DIR/.githooks" ]; then
    git config core.hooksPath .githooks
    echo "Configured git core.hooksPath -> .githooks"
fi

echo "Setup complete! Activate with: source venv/bin/activate"
