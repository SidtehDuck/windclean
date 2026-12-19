"""Cut aligned A/B listening clips from a sync.json.

usage: make_ab.py SYNC_JSON OUT_DIR [SECONDS=10]

For each GoPro clip, 3 spots (25/50/75 %), mic time = offset + t*(1+drift).
Per spot writes 48 kHz 24-bit WAVs: _wind, _clean, _LR (L wind, R clean)
and _sum (both mono, level-matched; echo/flam = misaligned).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000


def cut(path, start, dur):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-ss", f"{start:.6f}",
         "-t", f"{dur:.6f}", "-map", "0:a:0", "-af", "pan=mono|c0=c0",
         "-ar", str(SR), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def main():
    sync = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    dur = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    for clip in sync["clips"]:
        fit = clip["fit"]
        name = Path(clip["file"]).stem
        for frac in (0.25, 0.5, 0.75):
            t = round(clip["dur_s"] * frac)
            m = fit["offset_s"] + t * (1 + fit["drift_ppm"] * 1e-6)
            w, c = cut(clip["file"], t, dur), cut(sync["mic"], m, dur)
            n = min(len(w), len(c))
            w, c = w[:n], c[:n]
            tag = f"{name}_t{t:04d}"
            sf.write(out / f"{tag}_wind.wav", w, SR, subtype="PCM_24")
            sf.write(out / f"{tag}_clean.wav", c, SR, subtype="PCM_24")
            sf.write(out / f"{tag}_LR.wav", np.stack([w, c], 1), SR, subtype="PCM_24")
            mix = w / (np.sqrt(np.mean(w ** 2)) + 1e-9) + c / (np.sqrt(np.mean(c ** 2)) + 1e-9)
            sf.write(out / f"{tag}_sum.wav", 0.5 * mix / np.abs(mix).max(), SR, subtype="PCM_24")
            print(f"{tag}: gopro {t}s <-> mic {m:.3f}s")


if __name__ == "__main__":
    main()
