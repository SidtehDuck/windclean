"""Match-EQ baseline: one fixed EQ curve = sqrt(avg clean power / avg wind power)
over the train spans, 1/6-octave smoothed, clamped to +-30 dB, applied with
the input phase. Shows how much of the job is "just EQ"."""
import numpy as np
from scipy import signal

from .audio import SR

N_FFT, HOP = 4096, 1024


def _psd(x):
    _, _, S = signal.stft(x, SR, nperseg=N_FFT, noverlap=N_FFT - HOP)
    return np.mean(np.abs(S) ** 2, axis=1)


def fit_match_eq(data, splits):
    pw, pc = 0, 0
    for s in splits:
        a, b = (int(t * SR) for t in s["train"])
        w, c = data[s["name"]]
        pw, pc = pw + _psd(w[a:b]), pc + _psd(c[a:b])
    g = 10 * np.log10((pc + 1e-12) / (pw + 1e-12))
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    sm = np.empty_like(g)
    for i, fi in enumerate(f):
        lo, hi = fi * 2 ** (-1 / 12), fi * 2 ** (1 / 12)
        m = (f >= lo) & (f <= max(hi, lo + SR / N_FFT))
        sm[i] = g[m].mean() if m.any() else g[i]
    return np.clip(sm, -30, 30)


def apply_match_eq(x, gain_db):
    _, _, S = signal.stft(x, SR, nperseg=N_FFT, noverlap=N_FFT - HOP)
    S *= (10 ** (gain_db / 20))[:, None]
    _, y = signal.istft(S, SR, nperseg=N_FFT, noverlap=N_FFT - HOP)
    return y[: len(x)].astype(np.float32)
