@echo off
rem windclean installer for Windows: no admin needed. Installs uv (Python manager), Python 3.12, windclean and ffmpeg.
setlocal
cd /d "%~dp0"
echo.
echo  Installing windclean. This downloads about 1 GB and takes 5-15 minutes.
echo.
where uv >nul 2>nul
if errorlevel 1 (
  echo [1/4] Installing uv...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex" || goto :fail
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
) else (
  echo [1/4] uv already installed.
)
echo [2/4] Setting up Python 3.12...
uv venv --python 3.12 --allow-existing .venv || goto :fail
echo [3/4] Installing windclean and its packages (the big step)...
uv pip install --python .venv\Scripts\python.exe -e . || goto :fail
echo [4/4] Checking ffmpeg...
.venv\Scripts\python.exe -c "from windclean.audio import ensure_ffmpeg; ensure_ffmpeg()" || goto :fail
echo.
echo  All set! Drag your ride videos onto "windclean.bat" (or double-click it to pick files).
echo.
pause
exit /b 0
:fail
echo.
echo  Installation failed. Scroll up for the error, and report it at https://github.com/SidtehDuck/windclean/issues
pause
exit /b 1
