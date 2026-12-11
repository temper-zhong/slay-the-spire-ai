@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" "fleet.py" status
pause
