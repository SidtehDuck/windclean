"""Build sample-aligned (wind, clean) WAV pairs from sync.json files.

usage: build_pairs.py OUT_DIR SYNC_JSON [SYNC_JSON ...]

GoPro audio -> 48 kHz mono (L+R are identical). The mic is resampled with soxr
onto the GoPro clock: clean[n] = mic(offset + n*(1+drift)/48000), so drift is
removed over the whole clip, not just per chunk. Writes
OUT_DIR/<ride>_<clip>_{wind,clean}.wav (48 kHz float32) and pairs.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

SR = 48000


def load(path, sr=None):
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0", "-ac", "1"]
    if sr:
        cmd += ["-ar", str(sr)]
    raw = subprocess.run(cmd + ["-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def native_rate(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=sample_rate", "-of", "csv=p=0", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return int(out.strip())


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    pairs = []
    for sync_path in sys.argv[2:]:
        sync = json.loads(Path(sync_path).read_text())
        ride = Path(sync_path).parent.name
        fs_m = native_rate(sync["mic"])
        mic = load(sync["mic"])  # native rate, no extra resample
        for clip in sync["clips"]:
            fit, name = clip["fit"], f"{ride}_{Path(clip['file']).stem}"
            wind = load(clip["file"], SR)
            i0 = int(round(fit["offset_s"] * fs_m))
            need = int(np.ceil(len(wind) * (1 + fit["drift_ppm"] * 1e-6) * fs_m / SR)) + 64
            seg = mic[max(i0, 0) : i0 + need]
            clean = soxr.resample(seg, fs_m, SR / (1 + fit["drift_ppm"] * 1e-6), quality="VHQ")
            n = min(len(wind), len(clean))
            sf.write(out / f"{name}_wind.wav", wind[:n], SR, subtype="FLOAT")
            sf.write(out / f"{name}_clean.wav", clean[:n].astype(np.float32), SR, subtype="FLOAT")
            pairs.append({"name": name, "ride": ride, "dur_s": n / SR, "mic_rate": fs_m,
                          "offset_s": fit["offset_s"], "drift_ppm": fit["drift_ppm"]})
            print(f"{name}: {n / SR:.1f}s (mic {fs_m} Hz)", flush=True)
    (out / "pairs.json").write_text(json.dumps(pairs, indent=1))


if __name__ == "__main__":
    main()
