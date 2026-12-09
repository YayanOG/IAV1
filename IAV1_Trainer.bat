@echo off
setlocal
cd /d "%~dp0"

set "PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYTHONW%" (
    set "PYTHONW=%~dp0.venv\Scripts\python.exe"
)

start "" "%PYTHONW%" "%~dp0scripts\trainer_gui.py" %*
endlocal
