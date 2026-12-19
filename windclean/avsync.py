"""`avsync` command: runs tools/avsync.py (sync a separately recorded audio file to camera clips)."""
import sys
from pathlib import Path


def main():
    from .audio import ensure_ffmpeg
    ensure_ffmpeg()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from avsync import main as run
    run()
