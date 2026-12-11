@echo off
rem Start the Fahdon app (no console window). If nothing opens, run "python app\fahdon.py" to see errors.
cd /d "%~dp0app"
start "" pythonw fahdon.py %*
