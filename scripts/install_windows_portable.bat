@echo off
setlocal
cd /d "%~dp0.."
set "PY=%~dp0..\..\..\..\python_embeded\python.exe"
if not exist "%PY%" (
  echo Could not find the Python executable for ComfyUI Portable. See README.md.
  pause
  exit /b 1
)
"%PY%" -s -m pip install -r requirements.txt
if errorlevel 1 (
  echo Installation failed. Check the error above.
  pause
  exit /b 1
)
echo RV Studio dependencies installed. Restart ComfyUI.
pause
