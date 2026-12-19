"""Demo videos for the add-on bikes: GoPro mic -> windclean [-> the real clean mic], 12 s each, labelled on screen.

usage: bike_demos.py OUT_DIR [NAME [START_S]]   (one demo only, optionally from a chosen start)
For bikes whose bank comes from the same ride (Aprilia, XPulse 210), the demo stretch +-10 s is taken out of the bank
first, so windclean can't copy the real audio. XPulse 200's bank (Anini memos) wasn't recorded on the demo clip.
Each video is re-encoded to stay under GitHub's 10 MB attachment limit.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windclean import banks, cli, stitch  # noqa: E402
from windclean.audio import SR  # noqa: E402
from windclean.tracker import Tracker  # noqa: E402

DRIVE = Path("/run/media/sidd/My Passport/GoPro Footage")
FONT = "/usr/share/fonts/noto/NotoSans-Bold.ttf"
SEG = 12.0
HOLD_OUT = 10.0
DEMOS = [  # name, bank source, clean pair (or None), video, search window (s), caption
    ("aprilia_rs457_horsley", "aprilia", "aprilia_GX010365", DRIVE / "GoPro Horsley/GX010365.MP4", (105, 135),
     "Aprilia RS 457"),
    ("xpulse210_kailasagiri", "xpulse210", "kailasagiri_GX010349", DRIVE / "GoPro Kailasagiri/GX010349.MP4", (0, 285),
     "Hero XPulse 210, broken tarmac"),
    ("xpulse200_anini", "xpulse", None, DRIVE / "GoPro Anini/GX010455.MP4", (108, 108 + SEG),
     "Hero XPulse 200, mountain hairpins"),
]


def pick_start(pair, lo, hi):
    """Liveliest SEG s inside [lo, hi]: most confident engine pitch with the most rev movement (clean-mic labels)."""
    if pair is None or hi - lo <= SEG:
        return float(lo)
    sal = np.load(ROOT / f"data/aligned/{pair}_f0.npz")["sal"]
    f0 = np.load(ROOT / f"data/aligned/{pair}_f0fine.npy")[: len(sal)]
    lf = np.where(sal > 1.0, np.log2(np.maximum(f0, 1)), np.nan)
    best, t_best = -1e9, lo
    for t in np.arange(lo, hi - SEG, 0.5):
        w = lf[int((t - 0.256) * 100): int((t - 0.256 + SEG) * 100)]
        conf = np.mean(~np.isnan(w))
        score = conf * 2 + (np.nanstd(w) if conf > 0.3 else 0)
        if score > best:
            best, t_best = score, t
    return float(t_best)


def held_out_bank(src, t0):
    recs, sal_min = banks.load_recordings(src)
    if src in ("aprilia", "xpulse210"):  # recording 0 is the demo clip itself
        x, f0, sal, span, *terr = recs[0]
        sal = sal.copy()
        a, b = int((t0 - HOLD_OUT - 0.256) * 100), int((t0 + SEG + HOLD_OUT - 0.256) * 100)
        sal[max(0, a): max(0, b)] = 0.0
        recs[0] = (x, f0, sal, span, *terr)
    return stitch.Bank(recs, sal_min=sal_min)


def segment(tmp, n, video, t0, audio_args, label, sub):
    rot = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream_side_data=rotation", "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout.strip()
    label, sub = (t.replace("'", "").replace(":", "\\:") for t in (label, sub))  # drawtext option syntax
    sc, f1, f2, y2 = ("720:-2", 36, 22, 106) if rot.lstrip("-") == "90" else ("-2:720", 46, 26, 122)
    vf = (f"scale={sc},fps=30,format=yuv420p,"
          f"drawtext=fontfile={FONT}:text='{label}':x=40:y=36:fontsize={f1}:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=14,"
          f"drawtext=fontfile={FONT}:text='{sub}':x=40:y={y2}:fontsize={f2}:fontcolor=white@0.9:box=1:boxcolor=black@0.45:boxborderw=10")
    af = f"aformat=sample_rates=48000:channel_layouts=stereo,loudnorm=I=-16:TP=-1.5,aresample=48000,afade=t=in:d=0.25,afade=t=out:st={SEG - 0.3}:d=0.3"
    out = Path(tmp) / f"{n}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t0), "-t", str(SEG), "-i", str(video), *audio_args, "-t", str(SEG),
                    "-filter_complex", f"[0:v]{vf}[v];[1:a]{af}[a]", "-map", "[v]", "-map", "[a]",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-c:a", "aac", "-b:a", "160k", str(out)], check=True)
    return out


def under_10mb(parts, dst, tmp):
    lst = Path(tmp) / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    cat = Path(tmp) / "cat.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(cat)], check=True)
    kbps = int(9.3e6 * 8 / (SEG * len(parts)) / 1000) - 170
    log = Path(tmp) / "pass"
    for p in (1, 2):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(cat), "-c:v", "libx264", "-preset", "slow", "-b:v", f"{kbps}k",
                        "-pass", str(p), "-passlogfile", str(log)] +
                       (["-an", "-f", "mp4", "/dev/null"] if p == 1 else ["-c:a", "copy", "-movflags", "+faststart", str(dst)]),
                       check=True)
    return dst.stat().st_size / 1e6


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    tracker = Tracker()
    tracker.load_state_dict(torch.load(ROOT / "models/tracker.pt", map_location="cpu", weights_only=True))
    tracker.eval()
    only = sys.argv[2] if len(sys.argv) > 2 else None
    for name, src, pair, video, (lo, hi), caption in DEMOS:
        if only and name != only:
            continue
        t0 = float(sys.argv[3]) if len(sys.argv) > 3 else pick_start(pair, lo, hi)
        bank = held_out_bank(src, t0)
        n = 3 if pair else 2
        with tempfile.TemporaryDirectory() as tmp:
            wav = cli.process(video, bank, tracker, Path(tmp), log=lambda s: print(" ", s, flush=True))
            parts = [segment(tmp, "a", video, t0, ["-ss", str(t0), "-i", str(video)], f"1/{n}  GoPro mic", f"{caption}: what the camera recorded"),
                     segment(tmp, "b", video, t0, ["-ss", str(t0), "-i", str(wav)], f"2/{n}  windclean",
                             "rebuilt from recordings of this bike (this stretch held out)" if pair else "rebuilt from separate recordings of this bike")]
            if pair:
                parts.append(segment(tmp, "c", video, t0, ["-ss", str(t0), "-i", str(ROOT / f"data/aligned/{pair}_clean.wav")],
                                     f"3/{n}  Real clean mic", "a mic in the jacket on the same ride, for reference"))
            mb = under_10mb(parts, out / f"{name}.mp4", tmp)
        print(f"{name}: {t0:.1f}-{t0 + SEG:.1f} s, {len(parts)} parts, {mb:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
