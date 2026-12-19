@echo off
rem Drag ride videos onto this file, or double-click it to choose them.
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo windclean isn't installed yet: double-click "Install (Windows).bat" first.
  pause
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -m windclean.launcher %*
