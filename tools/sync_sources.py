"""Place GoPro clips on a long mic recording and measure clock drift.

usage: sync_sources.py OUT_DIR MIC_FILE GOPRO_FILE [GOPRO_FILE ...]

Waveform xcorr fails here (wind swamps the GoPro, mics differ), so:
1. coarse: engine-harmonic matching. Log spectrogram 60-1500 Hz at 20 fps,
   each bin detrended and whitened, then 60 s GoPro chunks (hop 30 s) are
   correlated against the whole mic track. Each chunk votes for an offset;
   the most-voted offset (0.1 s bins) wins.
2. fine: GCC-PHAT on Hann-windowed 10 s windows every 15 s (16 kHz,
   150-3000 Hz), searched +-150 ms around the coarse offset; robust line fit
   gives offset + drift (ppm).
Writes OUT_DIR/sync.json and OUT_DIR/sync.png.
"""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import fft, ndimage, signal

SR = 16000
SPEC_SR, SPEC_HOP = 8000, 400
FPS = SPEC_SR / SPEC_HOP


def load(path, sr=SR):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
         "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def bandpass(x, lo, hi, sr=SR):
    sos = signal.butter(4, [lo, hi], "bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def harmonic_spec(x16):
    x = signal.resample_poly(x16, SPEC_SR, SR).astype(np.float32)
    f, _, S = signal.stft(x, SPEC_SR, nperseg=2048, noverlap=2048 - SPEC_HOP,
                          boundary=None, padded=False)
    L = np.log(np.abs(S[(f >= 60) & (f <= 1500)]) ** 2 + 1e-10)
    L -= ndimage.uniform_filter1d(L, 200, axis=1, mode="nearest")
    L = (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-6)
    return L.astype(np.float32)


def coarse(mic_spec, gp_spec, chunk_s=60, hop_s=30):
    N, W = mic_spec.shape[1], int(chunk_s * FPS)
    n = fft.next_fast_len(N + W)
    MF = fft.rfft(mic_spec, n, axis=1)
    votes = []
    starts = list(range(0, max(gp_spec.shape[1] - W, 0) + 1, int(hop_s * FPS)))
    for s0 in starts:
        g = gp_spec[:, s0 : s0 + W]
        cc = fft.irfft((MF * np.conj(fft.rfft(g, n, axis=1))).sum(0), n)[: N - W]
        cc /= mic_spec.shape[0] * W
        k = int(np.argmax(cc))
        m = cc.copy(); m[max(0, k - 40) : k + 40] = -1
        votes.append({"gp_t": s0 / FPS, "offset_s": round((k - s0) / FPS, 1),
                      "corr": float(cc[k]), "ratio": float(cc[k] / m.max())})
    # chunks within 0.2 s of each other vote together
    counts = Counter(v["offset_s"] for v in votes)
    best = max(counts, key=lambda o: sum(c for o2, c in counts.items() if abs(o2 - o) <= 0.2))
    agree = [v for v in votes if abs(v["offset_s"] - best) <= 0.2]
    return best, len(agree), len(votes), votes


def gcc_phat(a, b, max_lag):
    n = fft.next_fast_len(2 * len(a))
    R = fft.rfft(a, n) * np.conj(fft.rfft(b, n))
    cc = fft.irfft(R / (np.abs(R) + 1e-12), n)
    cc = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
    k = int(np.argmax(cc))
    conf = cc[k] / (np.std(cc) + 1e-12)
    d = 0.0
    if 0 < k < len(cc) - 1:
        y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
    return k - max_lag + d, float(conf)  # + means a (mic) is later than b


def fine(mic_bp, gp_bp, off_s, win_s=10, hop_s=15, search_s=0.15):
    W, S = int(win_s * SR), int(search_s * SR)
    win = np.hanning(W).astype(np.float32)
    rows = []
    for t0 in np.arange(0, len(gp_bp) / SR - win_s, hop_s):
        g0, m0 = int(t0 * SR), int(round((t0 + off_s) * SR))
        if m0 < 0 or m0 + W > len(mic_bp):
            continue
        lag, conf = gcc_phat(mic_bp[m0 : m0 + W] * win, gp_bp[g0 : g0 + W] * win, S)
        rows.append((float(t0 + win_s / 2), float(off_s - lag / SR), conf))
    return rows


def robust_line(rows, min_conf):
    r = np.array([x for x in rows if x[2] >= min_conf])
    if len(r) < 3:
        return None
    t, y = r[:, 0], r[:, 1]
    # start from a flat line at the median lag so outliers can't drag the fit
    p = np.array([0.0, np.median(y)])
    keep = np.abs(y - np.polyval(p, t)) < 0.02
    for _ in range(5):
        if keep.sum() < 3:
            return None
        p = np.polyfit(t[keep], y[keep], 1)
        res = y - np.polyval(p, t)
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-6
        keep = np.abs(res) < max(5 * 1.4826 * mad, 0.002)
    p = np.polyfit(t[keep], y[keep], 1)
    res = (y - np.polyval(p, t))[keep]
    return {"offset_s": float(p[1]), "drift_ppm": float(p[0] * 1e6),
            "n_used": int(keep.sum()), "n_conf": len(t), "n_windows": len(rows),
            "resid_ms_rms": float(np.sqrt(np.mean(res ** 2)) * 1e3)}


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    mic_path, gp_paths = sys.argv[2], sys.argv[3:]
    print("loading mic", mic_path, flush=True)
    mic = load(mic_path)
    mic_spec, mic_bp = harmonic_spec(mic), bandpass(mic, 150, 3000)
    result = {"mic": mic_path, "mic_dur_s": len(mic) / SR, "clips": []}
    fig, axes = plt.subplots(len(gp_paths), 1, figsize=(10, 3 * len(gp_paths)), squeeze=False)
    for ax, gp_path in zip(axes[:, 0], gp_paths):
        print("loading", gp_path, flush=True)
        gp = load(gp_path)
        off, n_agree, n_votes, votes = coarse(mic_spec, harmonic_spec(gp))
        rows = fine(mic_bp, bandpass(gp, 150, 3000), off)
        fit = robust_line(rows, min_conf=4.0)
        result["clips"].append({"file": gp_path, "dur_s": len(gp) / SR,
                                "coarse_offset_s": off, "votes_agree": n_agree,
                                "votes_total": n_votes, "votes": votes,
                                "fit": fit, "windows": rows})
        print(f"  coarse: starts at mic {off:.1f}s ({n_agree}/{n_votes} chunks agree)")
        print(f"  fine:   {fit}", flush=True)
        r = np.array(rows)
        if len(r):
            sc = ax.scatter(r[:, 0], (r[:, 1] - off) * 1e3, c=r[:, 2], s=14, cmap="viridis")
            fig.colorbar(sc, ax=ax, label="GCC-PHAT conf")
            if fit:
                tt = np.array([0, len(gp) / SR])
                ax.plot(tt, (fit["offset_s"] + fit["drift_ppm"] * 1e-6 * tt - off) * 1e3, "r-")
        ax.set_title(f"{Path(gp_path).name} @ mic {off:.1f}s ({n_agree}/{n_votes} chunks agree)")
        ax.set_xlabel("gopro time (s)"); ax.set_ylabel("offset - coarse (ms)")
    fig.tight_layout(); fig.savefig(out / "sync.png", dpi=110)
    (out / "sync.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
