"""The double-click / drag-and-drop front end: windclean.bat (Windows), windclean.app (macOS), windclean.sh (Linux).

Videos dropped on the launcher arrive as arguments; with none, a file picker opens (or a prompt, if there's no
display). Asks road or off-road, writes the results to a `windclean` folder next to the first video, opens it.
"""
import os
import subprocess
import sys
from pathlib import Path

from .cli import EXTS


def _pick_files():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        files = filedialog.askopenfilenames(title="windclean: choose your ride videos",
                                            filetypes=[("Videos and audio", " ".join(f"*{e} *{e.upper()}" for e in sorted(EXTS))),
                                                       ("All files", "*")])
        root.destroy()
        return list(files)
    except Exception:  # no display or no tkinter: ask in the terminal instead
        s = input("Drag a video into this window (or type its path) and press Enter:\n> ").strip()
        return [s.strip("'\"")] if s else []


def _open_folder(p):
    try:
        if sys.platform == "win32":
            os.startfile(p)  # noqa: S606 (local folder we just wrote)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(p)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def main():
    print("windclean: wind-wrecked ride audio -> the sound of your bike\n")
    files = [f for f in (sys.argv[1:] or _pick_files()) if f]
    files = [Path(f) for f in files if Path(f).exists()]
    if not files:
        input("No video chosen. Press Enter to close.")
        return
    print("Videos:")
    for f in files:
        print(f"  {f.name}")
    ans = input("\nIs this off-road / trail footage? Type y for yes, or just press Enter for road: ").strip().lower()
    offroad = ans.startswith("y")
    out = (files[0] if files[0].is_dir() else files[0].parent) / "windclean"
    print(f"\nWorking ({'off-road' if offroad else 'road'} mode). This takes about half the video's length on a "
          f"typical laptop; leave this window open.\n", flush=True)
    from .cli import main as run
    failed = len(files)
    try:
        failed = run([str(f) for f in files] + ["-o", str(out), "--mux"] + (["--offroad"] if offroad else []))
    except SystemExit as e:
        print(f"\nwindclean stopped: {e}")
    except Exception as e:
        print(f"\nSomething went wrong: {e}")
    if failed:
        print(f"\n{failed} of {len(files)} file(s) failed (see above). If it keeps happening, please report it at\n"
              "https://github.com/SidtehDuck/windclean/issues")
    if failed < len(files):
        print(f"\nDone. Your files are in: {out}\n"
              "  *_clean.mov  your video with the new sound (original video quality, untouched)\n"
              "  *_clean.wav  just the new sound, for your video editor")
        _open_folder(out)
    input("\nPress Enter to close.")


if __name__ == "__main__":
    main()
