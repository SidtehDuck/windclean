#!/bin/bash
# windclean installer for macOS: no admin needed. Installs uv (Python manager), Python 3.12, windclean and ffmpeg,
# then builds windclean.app (drag videos onto it).
cd "$(dirname "$0")" || exit 1
fail() { echo; echo "Installation failed. Scroll up for the error, and report it at https://github.com/SidtehDuck/windclean/issues"; read -r -p "Press Enter to close."; exit 1; }
echo; echo "Installing windclean. This downloads about 1 GB and takes 5-15 minutes."; echo
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "[1/5] Installing uv..."; curl -LsSf https://astral.sh/uv/install.sh | sh || fail
else
  echo "[1/5] uv already installed."
fi
export PATH="$HOME/.local/bin:$PATH"
echo "[2/5] Setting up Python 3.12..."; uv venv --python 3.12 --allow-existing .venv || fail
echo "[3/5] Installing windclean and its packages (the big step)..."; uv pip install --python .venv/bin/python -e . || fail
echo "[4/5] Checking ffmpeg..."; .venv/bin/python -c "from windclean.audio import ensure_ffmpeg; ensure_ffmpeg()" || fail
echo "[5/5] Building windclean.app..."
HERE="$(pwd)"
rm -rf windclean.app
osacompile -o windclean.app - <<OSA || fail
on run
	tell application "Terminal"
		activate
		do script "'${HERE}/.venv/bin/python' -m windclean.launcher; exit"
	end tell
end run
on open theFiles
	set args to ""
	repeat with f in theFiles
		set args to args & " " & quoted form of POSIX path of f
	end repeat
	tell application "Terminal"
		activate
		do script "'${HERE}/.venv/bin/python' -m windclean.launcher" & args & "; exit"
	end tell
end open
OSA
echo; echo "All set! Drag your ride videos onto windclean.app (or double-click it to pick files)."
echo "Tip: drag windclean.app to your Dock to keep it handy."; echo
read -r -p "Press Enter to close."
