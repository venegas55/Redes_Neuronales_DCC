#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "=== Red_Neur Environment Setup (macOS / Linux) ==="

if command -v uv >/dev/null 2>&1; then
    echo "Found 'uv'. Syncing Python 3.12 virtual environment into .venv..."
    uv venv --python 3.12 --clear .venv
    uv pip install --python .venv/bin/python -r requirements.txt
else
    PYTHON_BIN=""
    for candidate in python3.12 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1; then
            if "$candidate" -c 'import sys; exit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>/dev/null; then
                PYTHON_BIN="$candidate"
                break
            fi
        fi
    done

    if [ -z "$PYTHON_BIN" ]; then
        echo "ERROR: Python 3.12 was not found on PATH." >&2
        echo "Install Python 3.12 (or install 'uv' from https://docs.astral.sh/uv/ which fetches Python 3.12 automatically)." >&2
        exit 1
    fi

    echo "Using $PYTHON_BIN ($("$PYTHON_BIN" --version))"
    "$PYTHON_BIN" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi

echo "Registering Jupyter kernel 'Red_Neur (Python 3.12)'..."
.venv/bin/python -m ipykernel install --user --name red-neur --display-name "Red_Neur (Python 3.12)"

if ! .venv/bin/python -c "import tkinter" 2>/dev/null; then
    echo ""
    echo "WARNING: Tkinter is not available for Python 3.12 (needed only for A3 GUI app.py)."
    if [[ "$(uname -s)" == "Darwin" ]]; then
        echo "  On macOS (Homebrew): brew install python-tk@3.12"
    else
        echo "  On Ubuntu/Debian: sudo apt update && sudo apt install -y python3-tk"
        echo "  On Fedora:        sudo dnf install -y python3-tkinter"
    fi
fi

echo ""
echo "Done! Next steps:"
echo "  - Open this folder in VS Code and select the '.venv' interpreter/kernel."
echo "  - Or activate manually: source .venv/bin/activate"
