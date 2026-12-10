@echo off
setlocal
cd /d "%~dp0"

set "PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYTHONW%" (
    set "PYTHONW=%~dp0.venv\Scripts\python.exe"
)
if not exist "%PYTHONW%" (
    echo [ERROR] No se encontro el entorno virtual .venv en "%~dp0.venv".
    pause
    exit /b 1
)

start "IAV1 Studio" /D "%~dp0" "%PYTHONW%" "%~dp0scripts\studio_server.py" --launch-app %*
endlocal
