#!/usr/bin/env bash
# MindCheck — one-click demo launcher (Linux / macOS)
set -e

cd "$(dirname "$0")"

# Use .venv if present, otherwise fall back to system Python
if [ -f ".venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
else
    echo "[WARN] .venv not found — using system Python."
    echo "       Run: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
fi

echo ""
echo "Starting MindCheck..."
echo "Open your browser at http://localhost:8501"
echo "Press Ctrl+C to stop."
echo ""

python -m streamlit run src/ui/app.py --server.port 8501 --browser.gatherUsageStats false
