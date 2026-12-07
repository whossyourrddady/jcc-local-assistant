@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
set "JCC_HOME=%~dp0var"
set "PYTHONUTF8=1"
start "" "%~dp0.venv\Scripts\pythonw.exe" -m jccbrain.cli
