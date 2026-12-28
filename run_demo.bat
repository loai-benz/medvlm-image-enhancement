@echo off
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
    echo Error: uv is not installed. See DEMO_SETUP.md.
    pause
    exit /b 1
)
echo Starting MedVLM Presentation Demo on http://127.0.0.1:7860 ...
uv run --frozen python app.py
pause
