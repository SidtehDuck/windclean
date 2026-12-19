"""Physically plausible RPM target from a twitchy tracked f0.

An engine's RPM is tied to road speed through the gear, and road speed changes
slowly (vehicle inertia). So within a gear, log RPM moves in smooth ramps
(roughly constant acceleration); the only fast events are shifts, throttle
blips and clutch-in revs, and they are rare. That is what L1 trend filtering
produces: a piecewise-linear log f0 with a few kinks, fitted robustly (L1 data
term) so tracker glitches are ignored instead of averaged into wobble.

    minimise  sum_i w_i |y_i - x_i|  +  lam * sum_k |x_{k-1} - 2 x_k + x_{k+1}|

solved by IRLS on a 50 ms grid, then corners rounded with a short smoother.
"""
import numpy as np
from scipy import signal, sparse
from scipy.sparse.linalg import spsolve

DT = 0.05  # solve on a 50 ms grid


def l1_trend(y, w, lam, iters=40, eps_d=0.01, eps_k=1e-4):
    n = len(y)
    D = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    x = signal.medfilt(y, 9)
    for _ in range(iters):
        a = w / np.maximum(np.abs(y - x), eps_d)
        b = 1 / np.maximum(np.abs(D @ x), eps_k)
        M = sparse.diags(a) + lam * (D.T @ sparse.diags(b) @ D)
        x = spsolve(M.tocsc(), a * y)
    return x


def evidence(use):
    """How well the GoPro hears the engine, 0..1 per frame: share of the last ~1 s where the classic
    harmonic tracker agrees with the learned one (tracker.track_file's second output)."""
    return np.clip(signal.medfilt(np.asarray(use, float), 101), 0, 1)


def rpm_prior(f0, conf=None, lam=None, round_s=0.25, f0_max=None):
    """f0 per 10 ms frame (Hz) -> smoothed physically plausible f0 (Hz), same length.
    conf (0..1 per frame, optional): engine evidence. Where the GoPro hears nothing, the data term fades to
    5 % and the trend term wins: smooth ramps, i.e. a smooth rider (Sid: roll off gently, ease back on).
    Test spans: same accuracy (71.7 vs 71.9 % within 100 c), direction changes 1.08 -> 0.81 /s.
    f0_max (optional): pitch the bike never reaches (above its bank); frames above it are tracker glitches and
    get no weight (Spiti GX010170: a 14,000 rpm spike in the first seconds)."""
    import os
    lam = float(os.environ.get("PHYS_LAM", 2.5)) if lam is None else lam
    n = len(f0)
    t = np.arange(n) * 0.01
    tg = np.arange(0, t[-1] + DT, DT)
    lf = np.log2(np.maximum(f0, 5.0))
    lf = signal.medfilt(lf, 5)
    bad = np.zeros(n, bool) if f0_max is None else lf > np.log2(f0_max)
    if bad.any() and not bad.all():  # glitches: bridge them from their neighbours, then give them no weight
        lf = np.interp(t, t[~bad], lf[~bad])
    y = np.interp(tg, t, lf)
    w = np.ones(len(tg)) if conf is None else 0.05 + 0.95 * np.interp(tg, t, conf.astype(float))
    w = w * (1 - 0.999 * (np.interp(tg, t, bad.astype(float)) > 0))
    x = l1_trend(y, w, lam)
    k = max(int(round_s / DT) | 1, 3)
    if len(x) > k:
        x = signal.savgol_filter(x, k, 1)
    return (2 ** np.interp(t, tg, x)).astype(np.float32)


OFFROAD_SMOOTH = 5  # frames


def offroad_target(f0, f0_max=None, k=11):
    """--offroad: the tracker's f0 almost as is. On Kailasagiri trail the GoPro tracker is 98-99 % within 100 c
    (median error 20 rpm) and its throttle texture matches the clean mic (4.1-4.3 vs 4.0-5.1 reversals/s), while
    rpm_prior's trend filter, even at lam 0.03, flattens it to <= 1.8/s: highway riding on a trail (Sid). So only a
    0.11 s median (single-frame glitches), the f0_max bridge and a 50 ms polish."""
    lf = np.log2(np.maximum(f0, 5.0))
    lf = signal.medfilt(lf, k)
    if f0_max is not None:
        bad = lf > np.log2(f0_max)
        if bad.any() and not bad.all():
            t = np.arange(len(lf))
            lf = np.interp(t, t[~bad], lf[~bad])
    if len(lf) > OFFROAD_SMOOTH:  # the tracker moves in grid steps (73-83 % flat frames); 50 ms rounds them off,
        lf = signal.savgol_filter(lf, OFFROAD_SMOOTH, 2)  # 90 ms+ starts eating the texture (3.9 -> 3.0 rev/s)
    return (2 ** lf).astype(np.float32)
