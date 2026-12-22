@echo off
setlocal
cd /d "%~dp0.."
set "PY=%~dp0..\..\..\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\..\..\..\python_embeded\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" scripts\inswapper_probe.py %*
if errorlevel 1 echo Test incomplete. Check the console and any partial report.
pause
