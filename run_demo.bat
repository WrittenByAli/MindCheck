@echo off
REM MindCheck — one-click demo launcher (Windows)
setlocal

cd /d "%~dp0"

REM Use .venv if present, otherwise fall back to system Python
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) else (
    echo [WARN] .venv not found — using system Python. Run: python -m venv .venv ^& .venv\Scripts\activate ^& pip install -r requirements.txt
)

echo.
echo Starting MindCheck...
echo Open your browser at http://localhost:8501
echo Press Ctrl+C to stop.
echo.

python -m streamlit run src/ui/app.py --server.port 8501 --browser.gatherUsageStats false
