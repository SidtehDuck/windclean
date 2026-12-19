"""Tone-match new clean recordings to the reference jacket mic and mark the usable sections.

usage: prep_ride.py OUT_DIR PAIR_NAME [PAIR_NAME ...]
Needs data/aligned/<name>_{clean.wav,f0.npz} and models/target_tone.npy (long-term spectrum of the
Sunset jacket recording over calm, engine-on frames: the tone Sid likes).
Per pair:
- usable sections: engine pitch clear (salience > SAL) and calm (windness < WIND), 1 s median-smoothed,
  at least MIN_SEG long -> data/aligned/<name>_segments.json [[start_s, end_s], ...] (clean-label time base)
- match-EQ: own long-term spectrum over the usable frames -> target tone, 1/3-octave smoothed, level-neutral at
  300-1000 Hz, clipped to +-MAX_DB -> data/aligned/<name>_clean_eq.wav (full length, same alignment)
- listening: OUT_DIR/<name>/{1_raw,2_eq}_excerpt.wav (the longest section, 20 s) and 3_all_sections_eq.wav
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windclean.audio import SR, norm_gain  # noqa: E402
from windclean.windness import windness  # noqa: E402

SAL, WIND, MIN_SEG, MAX_DB = 0.8, -31.0, 4.0, 12.0
N, HOP = 8192, 2048


def sections(ok, min_s=MIN_SEG):
    ok = signal.medfilt(ok.astype(float), 101) > 0.5
    d = np.diff(np.r_[0, ok.astype(int), 0])
    return [[a / 100, b / 100] for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if (b - a) / 100 >= min_s]


def long_term(x, mask_frames):
    win, P, m = np.hanning(N), 0.0, 0
    for c in range(0, len(x) - N, HOP):
        k = int(round((c + N / 2) / SR * 100 - 25.6))
        if 0 <= k < len(mask_frames) and mask_frames[k]:
            P = P + np.abs(np.fft.rfft(x[c : c + N] * win)) ** 2; m += 1
    return P / max(m, 1)


def eq_curve(P_own, P_tgt):
    f = np.fft.rfftfreq(N, 1 / SR)
    g = 10 * np.log10((P_tgt + 1e-20) / (P_own + 1e-20))
    sm = np.array([g[(f >= fi * 2 ** (-1 / 6)) & (f <= max(fi * 2 ** (1 / 6), fi + SR / N))].mean() for fi in f])
    sm -= sm[(f >= 300) & (f <= 1000)].mean()
    sm[f < 20] = sm[np.argmax(f >= 20)]  # don't boost subsonics
    return np.clip(sm, -MAX_DB, MAX_DB)


def apply_eq(x, g_db):
    # linear-phase FIR from the EQ curve, applied by overlap-add: a whole-ride STFT needed ~5 GB of RAM
    h = np.fft.fftshift(np.fft.irfft(10 ** (g_db / 20), N)) * np.hanning(N)
    y = signal.oaconvolve(x.astype(np.float64), h)[N // 2 : N // 2 + len(x)]
    return y.astype(np.float32)


def main():
    out = Path(sys.argv[1])
    fr, P_tgt = np.load(ROOT / "models/target_tone.npy")
    norm = lambda z: (z * 0.1 / (np.std(z) + 1e-9)).clip(-0.97, 0.97).astype(np.float32)
    for name in sys.argv[2:]:
        x, _ = sf.read(ROOT / f"data/aligned/{name}_clean.wav", dtype="float32"); x = x * norm_gain(x)
        sal = np.load(ROOT / f"data/aligned/{name}_f0.npz")["sal"]
        ok = (sal > SAL) & (windness(x, len(sal)) < WIND)
        segs = sections(ok)
        mask = np.zeros(len(sal), bool)
        for a, b in segs:
            mask[int(a * 100) : int(b * 100)] = True
        g = eq_curve(long_term(x, mask), P_tgt)
        y = apply_eq(x, g)
        sf.write(ROOT / f"data/aligned/{name}_clean_eq.wav", y, SR, subtype="FLOAT")
        (ROOT / f"data/aligned/{name}_segments.json").write_text(json.dumps(segs))
        d = out / name; d.mkdir(parents=True, exist_ok=True)
        a, b = max(segs, key=lambda s: s[1] - s[0])
        i0, i1 = int((a + 0.256) * SR), int((a + 0.256 + min(20, b - a)) * SR)
        sf.write(d / "1_raw_excerpt.wav", norm(x[i0:i1]), SR, subtype="PCM_24")
        sf.write(d / "2_eq_excerpt.wav", norm(y[i0:i1]), SR, subtype="PCM_24")
        fade = np.hanning(int(0.1 * SR)); h = len(fade) // 2
        parts = []
        for s0, s1 in segs:
            p = y[int((s0 + 0.256) * SR) : int((s1 + 0.256) * SR)].copy()
            p[:h] *= fade[:h]; p[-h:] *= fade[h:]; parts.append(p)
        sf.write(d / "3_all_sections_eq.wav", norm(np.concatenate(parts)), SR, subtype="PCM_24")
        f = np.fft.rfftfreq(N, 1 / SR)
        at = lambda hz: g[np.argmin(np.abs(f - hz))]
        print(f"{name}: {len(segs)} sections, {sum(b - a for a, b in segs) / 60:.1f} min of {len(x) / SR / 60:.1f}; "
              f"EQ dB @60/150/500/2k/5k Hz: {at(60):+.1f} {at(150):+.1f} {at(500):+.1f} {at(2000):+.1f} {at(5000):+.1f}", flush=True)


if __name__ == "__main__":
    main()
