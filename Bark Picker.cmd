@echo off
cd /d "%~dp0"
if not exist "backend\.audio-venv\Scripts\pythonw.exe" (
  echo Missing Approach 2 Python environment.
  pause
  exit /b 1
)
start "" "backend\.audio-venv\Scripts\pythonw.exe" -I -B -S "balanced\bark_picker.py"
