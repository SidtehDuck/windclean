"""Objective proxies for "does this sound glitchy / twitchy" (no reference needed for most).

- flux: mean positive log-mel change per 5 ms frame (dB). Splices, grain seams and
  level jumps show up as spikes; clicks/s counts frames above CLICK_DB.
- jitter: median |2nd difference| of the output's own refined f0 (cents per 10 ms^2).
  Twitchy throttle and per-grain pitch steps raise it; a real engine is smooth.
- f0 error vs a reference (cents), when one exists.
"""
import numpy as np
from scipy import signal

from . import pitch
from .audio import SR

CLICK_DB = 3.0


def _mel_fb(n_fft, n_mels=64, fmin=30, fmax=8000):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = imel(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    f = np.fft.rfftfreq(n_fft, 1 / SR)
    fb = np.zeros((n_mels, len(f)))
    for i in range(n_mels):
        lo, c, hi = pts[i : i + 3]
        fb[i] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0, None)
    return fb


def flux(x):
    f, t, S = signal.stft(x, SR, nperseg=1024, noverlap=1024 - 240)
    L = 10 * np.log10(_mel_fb(1024) @ (np.abs(S) ** 2) + 1e-10)
    d = np.clip(np.diff(L, axis=1), 0, None).mean(0)
    loud = L.max(0)[1:] > L.max() - 50  # ignore near-silence
    return d[loud]


def discontinuity(x):
    """Frame-to-frame change of the harmonic spectrum (40-2000 Hz, 43 ms windows, 10 ms hop), dB.
    Real engines evolve smoothly; splices and grain seams make it jump."""
    f, t, S = signal.stft(x, SR, nperseg=2048, noverlap=2048 - 480)
    m = (f >= 40) & (f <= 2000)
    L = 20 * np.log10(np.abs(S[m]) + 1e-9)
    L = np.maximum(L, L.max() - 60)
    d = np.abs(np.diff(L, axis=1)).mean(0)
    return d[L.max(0)[1:] > L.max() - 50]


def texture(x):
    """Spectral-shape change between 100 ms windows 100 ms apart (level-free, dB) and loudness
    change per 50 ms (dB). Grain/source switching flips texture every ~100 ms; real engines don't."""
    f, t, S = signal.stft(x, SR, nperseg=4800, noverlap=2400)
    P = np.abs(S) ** 2
    L = 10 * np.log10(_mel_fb(4800, 48, 40, 6000) @ P + 1e-10)
    L = np.maximum(L, L.max() - 60)
    loud = 10 * np.log10(P.sum(0) + 1e-10)
    keep = loud[2:] > loud.max() - 40
    shape = L - L.mean(0)
    d = np.abs(shape[:, 2:] - shape[:, :-2]).mean(0)[keep]
    return d, np.abs(np.diff(loud))[1:][keep]


_F0_CACHE = {}


def f0_of(x):
    key = (len(x), float(np.abs(x[:: 997]).sum()))
    if key in _F0_CACHE:
        return _F0_CACHE[key]
    f0, sal, _ = pitch.track(x)
    times = np.arange(len(f0)) * 0.01 + 0.256
    _F0_CACHE[key] = (pitch.refine(x, f0, times), sal)
    return _F0_CACHE[key]


def report(x, ref=None):
    fl = flux(x)
    f0, sal = f0_of(x)
    ok = sal > 1.0
    lf = np.log2(np.maximum(f0, 5))
    d2 = np.abs(np.diff(lf, 2)) * 1200
    ok2 = ok[1:-1] & ok[:-2] & ok[2:]
    dc = discontinuity(x)
    tx, dl = texture(x)
    out = dict(tex_mean=float(tx.mean()), tex_p95=float(np.percentile(tx, 95)), loud_step=float(dl.mean()), disc_mean=float(dc.mean()), disc_p99=float(np.percentile(dc, 99)), flux_mean=float(fl.mean()), flux_p99=float(np.percentile(fl, 99)),
               clicks_per_s=float((fl > CLICK_DB).sum() / (len(x) / SR)),
               jitter_cents=float(np.median(d2[ok2])) if ok2.any() else float("nan"),
               confident=float(ok.mean()))
    if ref is not None:
        f0r, salr = f0_of(ref)
        n = min(len(f0), len(f0r))
        m = (salr[:n] > 1.0)
        e = np.abs(np.log2(f0[:n][m] / f0r[:n][m])) * 1200
        out["f0_err_cents_med"] = float(np.median(e)) if m.any() else float("nan")
        out["f0_within_100c"] = float(np.mean(e < 100)) if m.any() else float("nan")
    return out
