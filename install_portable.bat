@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0..\..\..\python_embeded\python.exe"
if not exist "%PY%" (
  echo ComfyUI portable Python nije pronadjen. Pogledaj README.md.
  pause
  exit /b 1
)
"%PY%" -s -m pip install -r requirements.txt
if errorlevel 1 (
  echo Instalacija nije uspela. Pogledaj poruku iznad.
  pause
  exit /b 1
)
echo Zavisnosti za RV Studio su instalirane. Restartuj ComfyUI.
pause
