#!/usr/bin/env bash
# windclean installer for Linux: installs uv, Python 3.12, windclean (CPU PyTorch unless an NVIDIA GPU is present)
# and ffmpeg (if missing). Then run:  ./windclean.sh [videos...]
set -e
cd "$(dirname "$0")"
command -v uv >/dev/null 2>&1 || [ -x "$HOME/.local/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 --allow-existing .venv
if ! command -v nvidia-smi >/dev/null 2>&1; then  # skip the 3 GB CUDA build
  uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
fi
uv pip install --python .venv/bin/python -e .
.venv/bin/python -c "from windclean.audio import ensure_ffmpeg; ensure_ffmpeg()"
echo "All set: ./windclean.sh [videos...]  (no arguments opens a file picker)"
