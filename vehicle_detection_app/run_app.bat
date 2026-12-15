@echo off
cd /d "%~dp0"
echo Starting Vehicle Detection App...
echo Open http://127.0.0.1:8000 and set Detection Mode to "Vehicles Only (17 BD Classes)"
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py
) else if exist "..\.venv\Scripts\python.exe" (
    "..\.venv\Scripts\python.exe" app.py
) else (
    python app.py
)

echo.
pause
