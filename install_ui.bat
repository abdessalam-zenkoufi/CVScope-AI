@echo off
title Install Desktop UI Libraries

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] venv folder not found!
    pause
    exit /b 1
)

call venv\Scripts\activate.bat

echo ===================================================
echo Installing CustomTkinter and pypdf...
echo ===================================================
pip install customtkinter pypdf

echo.
echo ===================================================
echo UI Libraries Installed Successfully!
echo ===================================================
pause
