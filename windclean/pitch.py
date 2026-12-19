"""Engine pitch (f0) estimation: harmonic salience + Viterbi smoothing.

Used to make labels from the clean mic (crisp harmonics) and as the hand-built
baseline tracker on GoPro audio. Works at 4 kHz with a 0.5 s window (1.95 Hz
bins); 10 ms hop. f0 grid is log-spaced 7.5-120 Hz (1/96 octave): idle
(~1000 rpm single = 8.3 Hz) up to the twin's half-order at high rpm.
"""
import numpy as np
from scipy import signal

FS = 4000
HOP = 40  # 10 ms
N_FFT = 2048
F0_GRID = 7.5 * 2 ** (np.arange(0, 4 * 96 + 1) / 96)  # 7.5 .. 120 Hz, 385 bins (idle included)


def downsample(x48):
    return signal.resample_poly(x48, 1, 12).astype(np.float32)


def salience(x4k, harmonics=range(1, 17)):
    """(n_f0, frames) mean log-magnitude at k*f0, each freq bin median-normalised."""
    f, _, S = signal.stft(x4k, FS, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None, padded=False)
    L = np.log(np.abs(S) + 1e-9)
    L -= np.median(L, axis=1, keepdims=True)
    return salience_from(L, f[1] - f[0], harmonics)


def salience_from(L, df, harmonics=range(1, 17)):
    """Salience from a median-normalised log-magnitude (bins, frames)."""
    sal = np.zeros((len(F0_GRID), L.shape[1]), np.float32)
    hs = list(harmonics)
    for i, c in enumerate(F0_GRID):
        pos = np.array([k * c for k in hs if k * c < (L.shape[0] - 2) * df]) / df
        lo = np.floor(pos).astype(int); fr = (pos - lo)[:, None]
        sal[i] = ((1 - fr) * L[lo] + fr * L[lo + 1]).mean(0)
    return sal


def viterbi(sal, jump_cost=4.0):
    """Smooth f0 path through salience; cost per frame ~ |log2 ratio| * 96 bins."""
    n, T = sal.shape
    idx = np.arange(n)
    D = np.abs(idx[:, None] - idx[None, :]).astype(np.float32)
    trans = -jump_cost * D / 96 * 10  # ~1 salience unit per 1/10 octave jump
    trans[D > 24] = -1e9  # max 1/4 octave per 10 ms
    cost = sal[:, 0].copy()
    back = np.zeros((n, T), np.int16)
    for t in range(1, T):
        tot = cost[None, :] + trans
        back[:, t] = tot.argmax(1)
        cost = tot.max(1) + sal[:, t]
    path = np.empty(T, int); path[-1] = int(cost.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


def track(x48):
    """Returns (f0 Hz per 10 ms frame, salience at the path, grid index path)."""
    sal = salience(downsample(x48))
    path = viterbi(sal)
    return F0_GRID[path], sal[path, np.arange(sal.shape[1])], path


def agreement(est, ref, ok, tol_cents=50, octave=False):
    """Fraction of frames (where ok) with est within tol of ref (optionally octave-tolerant)."""
    r = np.log2(est[ok] / ref[ok]) * 1200
    if octave:
        r = (r + 600) % 1200 - 600
    return float(np.mean(np.abs(r) < tol_cents))


def refine(x48, f0_coarse, times, chunk_s=60.0, **kw):
    """Chunked wrapper around _refine (a 17 min file at n_fft 8192 is ~14 GB in one go)."""
    out = np.empty(len(times), np.float32)
    sr = kw.get("sr", 48000)
    pad = 1.0
    for c0 in np.arange(0, times[-1] + chunk_s, chunk_s):
        m = (times >= c0) & (times < c0 + chunk_s)
        if not m.any():
            continue
        a = max(int((c0 - pad) * sr), 0)
        seg = x48[a : int((c0 + chunk_s + pad) * sr)]
        out[m] = _refine(seg, f0_coarse[m], times[m] - a / sr, **kw)
    return out


def _refine(x48, f0_coarse, times, n_fft=8192, hop=480, ks=range(2, 13), sr=48000):
    """Sub-Hz f0 at `times` (s): for each harmonic k, the parabolic-interpolated
    log-magnitude peak within +-3 % of k*f0_coarse; f0 = prominence-weighted
    median of peak/k. Keeps f0_coarse where no harmonic stands out."""
    f, t, S = signal.stft(x48, sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="even")
    L = np.log(np.abs(S) + 1e-9)
    df = f[1] - f[0]
    fi = np.clip(np.round(np.interp(times, t, np.arange(len(t)))).astype(int), 0, len(t) - 1)
    out = f0_coarse.astype(np.float64).copy()
    for j, (c, col) in enumerate(zip(f0_coarse, fi)):
        est, wts = [], []
        for k in ks:
            lo, hi = int(k * c * 0.97 / df), int(np.ceil(k * c * 1.03 / df))
            if hi + 1 >= len(f) or lo < 1:
                continue
            seg = L[lo : hi + 1, col]
            p = lo + int(seg.argmax())
            y0, y1, y2 = L[p - 1, col], L[p, col], L[p + 1, col]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-9)
            prom = y1 - np.median(L[max(lo - 8, 0) : hi + 9, col])
            if prom > 1.0:
                est.append((p + np.clip(d, -0.5, 0.5)) * df / k); wts.append(prom)
        if len(est) >= 3:
            o = np.argsort(est); cw = np.cumsum(np.array(wts)[o])
            out[j] = np.array(est)[o][np.searchsorted(cw, cw[-1] / 2)]
    return out.astype(np.float32)


def octave_fix(x48, f0, thresh_db=8.0, t0=0.256, sr=48000, n_fft=8192):
    """Fix half-pitch labels: where the even harmonics (2,4,6,8 x f0) beat the odd ones (1,3,5,7 x f0) by
    more than thresh_db, the real fundamental is 2 x f0 (windy recordings fool the tracker this way).
    Smoothed over 0.5 s so a whole stretch flips together. Not for twins, whose half-order is real."""
    win = np.hanning(n_fft)
    df = sr / n_fft
    lead = np.zeros(len(f0))
    for i in range(0, len(f0), 5):  # every 50 ms, interpolated
        c = int((i * 0.01 + t0) * sr)
        seg = x48[max(c - n_fft // 2, 0) : c + n_fft // 2]
        if len(seg) < n_fft or f0[i] <= 0:
            continue
        F = 20 * np.log10(np.abs(np.fft.rfft(seg * win)) + 1e-9)
        amp = lambda k: F[max(int(round(k * f0[i] / df)) - 1, 0) : int(round(k * f0[i] / df)) + 2].max()
        lead[i] = np.mean([amp(k) for k in (2, 4, 6, 8)]) - np.mean([amp(k) for k in (1, 3, 5, 7)])
    idx = np.arange(0, len(f0), 5)
    lead = np.interp(np.arange(len(f0)), idx, lead[idx])
    lead = signal.medfilt(lead, 51)
    return np.where(lead > thresh_db, 2 * f0, f0).astype(np.float32), float(np.mean(lead > thresh_db))
