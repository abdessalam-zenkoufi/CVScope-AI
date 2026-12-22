@echo off
cd /d "%~dp0"
echo Starting AI Resume Classifier ^& Top-K Candidate Ranking (v10)...
"venv\Scripts\python.exe" app_gui.py
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] An error occurred while running the application.
    pause
)
