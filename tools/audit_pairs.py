"""Per-second audit of aligned pairs: wind, exhaust audibility, clipping, speech.

usage: audit_pairs.py ALIGNED_DIR OUT_DIR

Per 1 s hop (2 s window) and per pair writes OUT_DIR/<name>.csv and a timeline
plot, plus OUT_DIR/summary.json. Columns:
  wind_db   GoPro energy <120 Hz (wind rumble), dBFS
  gp_db     GoPro RMS, dBFS;  cl_db  clean RMS, dBFS
  audible   corr of log-spectrogram modulations 100-2000 Hz between the two
            mics (how much of the clean signal is still visible in the input)
  cl_clip   fraction of clean samples with |x| >= 0.98 (also gp_clip)
  speech_cl / speech_gp  max Silero VAD prob in the window
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import soxr
import torch
from scipy import signal
from silero_vad import load_silero_vad

SR = 48000


def db(x):
    return 10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)


def vad_track(model, x48):
    """Silero speech prob per 32 ms frame (16 kHz, 512-sample chunks)."""
    x = torch.from_numpy(soxr.resample(x48, SR, 16000).astype(np.float32))
    model.reset_states()
    probs = [model(x[i : i + 512], 16000).item() for i in range(0, len(x) - 512, 512)]
    return np.array(probs), 512 / 16000


def logspec(x):
    f, _, S = signal.stft(x, SR, nperseg=2048, noverlap=1024, boundary=None, padded=False)
    return f, np.log(np.abs(S) ** 2 + 1e-10)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    vad = load_silero_vad()
    sos_lf = signal.butter(4, 120, "lowpass", fs=SR, output="sos")
    summary = {}
    for pair in json.loads((src / "pairs.json").read_text()):
        name = pair["name"]
        w, _ = sf.read(src / f"{name}_wind.wav", dtype="float32")
        c, _ = sf.read(src / f"{name}_clean.wav", dtype="float32")
        w_lf = signal.sosfilt(sos_lf, w)
        f, Lw = logspec(w); _, Lc = logspec(c)
        band = (f >= 100) & (f <= 2000)
        Lw, Lc = Lw[band], Lc[band]
        fr_hop = 1024 / SR
        vc, vhop = vad_track(vad, c)
        vg, _ = vad_track(vad, w)
        rows = []
        for t in np.arange(0, len(w) / SR - 2, 1.0):
            a, b = int(t * SR), int((t + 2) * SR)
            fa, fb = int(t / fr_hop), int((t + 2) / fr_hop)
            A = Lw[:, fa:fb] - Lw[:, fa:fb].mean(1, keepdims=True)
            B = Lc[:, fa:fb] - Lc[:, fa:fb].mean(1, keepdims=True)
            audible = float((A * B).sum() / (np.sqrt((A ** 2).sum() * (B ** 2).sum()) + 1e-9))
            va, vb = int(t / vhop), int((t + 2) / vhop)
            rows.append({"t": float(t), "wind_db": db(w_lf[a:b]), "gp_db": db(w[a:b]),
                         "cl_db": db(c[a:b]), "audible": audible,
                         "gp_clip": float(np.mean(np.abs(w[a:b]) >= 0.98)),
                         "cl_clip": float(np.mean(np.abs(c[a:b]) >= 0.98)),
                         "speech_cl": float(vc[va:vb].max()), "speech_gp": float(vg[va:vb].max())})
        with open(out / f"{name}.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        summary[name] = {
            "dur_s": pair["dur_s"],
            "cl_db_median": float(np.median(R["cl_db"])), "gp_db_median": float(np.median(R["gp_db"])),
            "silent_clean_s": int(np.sum(R["cl_db"] < -60)),
            "clipped_clean_s": int(np.sum(R["cl_clip"] > 0.001)),
            "clipped_gp_s": int(np.sum(R["gp_clip"] > 0.001)),
            "speech_clean_s": int(np.sum(R["speech_cl"] > 0.6)),
            "speech_gp_s": int(np.sum(R["speech_gp"] > 0.6)),
            "audible_low_s": int(np.sum(R["audible"] < 0.1)),
            "audible_median": float(np.median(R["audible"])),
        }
        print(name, summary[name], flush=True)
        fig, ax = plt.subplots(3, 1, figsize=(14, 7), sharex=True)
        ax[0].plot(R["t"], R["wind_db"], label="GoPro <120 Hz (wind)")
        ax[0].plot(R["t"], R["gp_db"], label="GoPro RMS"); ax[0].plot(R["t"], R["cl_db"], label="clean RMS")
        ax[0].set_ylabel("dBFS"); ax[0].legend(loc="lower left", fontsize=8)
        ax[1].plot(R["t"], R["audible"], "k", lw=0.8); ax[1].set_ylabel("exhaust audible\nin input")
        ax[2].plot(R["t"], R["speech_cl"], label="speech (clean)", lw=0.8)
        ax[2].plot(R["t"], R["speech_gp"], label="speech (GoPro)", lw=0.8, alpha=0.7)
        ax[2].plot(R["t"], R["cl_clip"] * 100, "r", label="clean clip %", lw=0.8)
        ax[2].legend(loc="upper left", fontsize=8); ax[2].set_xlabel("clip time (s)")
        fig.suptitle(name); fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=90); plt.close(fig)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
