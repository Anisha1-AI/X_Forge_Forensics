@echo off
title X-Forge Forensics Server
echo ======================================================================
echo           X-FORGE FORENSICS: MULTI-STREAM DEEPFAKE AUTHENTICATION
echo ======================================================================
echo.

:: Check python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not found in PATH. Please install Python 3.11.
    pause
    exit /b 1
)

:: Check if virtual environment exists
if exist ".venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment (.venv)...
    call .venv\Scripts\activate.bat
)

echo [INFO] Starting X-Forge Forensics FastAPI backend...
echo [INFO] Dashboard will be available at: http://127.0.0.1:8000
echo [INFO] API Docs: http://127.0.0.1:8000/docs
echo.
python start_api.py
pause
