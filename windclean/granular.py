"""Concatenative exhaust synthesis from real clean recordings.

Grain bank: every 10 ms frame of the clean jacket mic (train spans only, so
val/test stay honest) with its engine f0 and f0 slope (on/off throttle cue);
frames with unreliable pitch labels are left out.

Render: for each 50 ms output hop, pick a source frame. Viterbi over the
nearest candidates: target cost = distance in (log f0, slope); join cost = 0
if the pick simply continues the previous pick in the source (long natural
runs), else a penalty. Each 100 ms Hann grain is read at rate f0_target /
f0_source (small pitch correction) and overlap-added; at a jump, the new
grain is shifted by up to half an engine cycle to best match the output so
far (WSOLA-style), so joins don't phase-cancel or flange.
Every output sample is real exhaust audio from the recordings.
"""
import numpy as np
from scipy import signal
from scipy.spatial import cKDTree

from .audio import SR, moving_avg

HOP = 2400  # 50 ms output hop
GRAIN = 2 * HOP
LABEL_T0 = 0.256
W_SLOPE = 0.15  # 1 oct/s of slope difference ~ 0.15 oct of f0 difference
W_CTX = 0.08  # 1 std of GoPro context (wind level / loudness) ~ 0.08 oct of f0 difference
JUMP_COST = 0.12  # in "octaves": prefer continuing source runs
N_CAND = 40


def slope(f0, dt=0.01, span=25):  # 0.5 s: a throttle state, not a per-grain flicker
    lf = np.log2(np.maximum(f0, 10))
    return np.gradient(signal.savgol_filter(lf, 2 * span + 1, 2) if len(lf) > 2 * span + 1 else lf, dt)


def smooth_f0(f0, dt=0.01, max_up=2.0, max_down=3.0):
    """Make a tracked f0 physically plausible: kill spikes (150 ms median), cap the
    slew rate (octaves/s; a crank can't change speed in 10 ms), then smooth."""
    lf = np.log2(np.maximum(f0, 10))
    lf = signal.medfilt(lf, 15)
    out = lf.copy()
    for i in range(1, len(out)):
        d = out[i] - out[i - 1]
        out[i] = out[i - 1] + np.clip(d, -max_down * dt, max_up * dt)
    back = out.copy()  # same limit backwards, then average: no lag
    for i in range(len(back) - 2, -1, -1):
        d = back[i] - back[i + 1]
        back[i] = back[i + 1] + np.clip(d, -max_up * dt, max_down * dt)
    lf = 0.5 * (out + back)
    if len(lf) > 31:
        lf = signal.savgol_filter(lf, 31, 2)
    return (2 ** lf).astype(np.float32)


def gopro_context(x, n_frames):
    """Per 10 ms frame (centred at j*10 ms): wind level (<120 Hz) and overall loudness
    of the GoPro audio, dB, smoothed over 0.5 s, z-scored per recording."""
    sos = signal.butter(4, 120, "lowpass", fs=SR, output="sos")
    feats = []
    for z in (signal.sosfilt(sos, x), x):
        e = moving_avg(z.astype(np.float64) ** 2, 480)[::480][:n_frames]
        e = np.pad(e, (0, max(0, n_frames - len(e))), mode="edge")
        db = 10 * np.log10(e + 1e-10)
        db = np.convolve(db, np.ones(50) / 50, "same")
        feats.append((db - np.median(db)) / (db.std() + 1e-6))
    return np.stack(feats, 1).astype(np.float32)


class GrainBank:
    def __init__(self, recordings):
        """recordings: list of (clean48k, gopro48k, f0_labels, sal_labels, (t_start, t_end)).
        f0_labels should be the refined (sub-Hz) track: grain pitch errors become audible jitter."""
        self.audio, rows = [], []
        for r, (x, gp, f0, sal, (a, b)) in enumerate(recordings):
            self.audio.append(x)
            t = np.arange(len(f0)) * 0.01 + LABEL_T0
            sl = slope(f0)
            if gp is None:  # unpaired clean recording: no GoPro context, match on RPM/throttle only
                ctx = np.zeros((len(t), 2), np.float32)
            else:
                ctx_all = gopro_context(gp, int(len(gp) / SR * 100) + 1)  # frames centred at j*10 ms
                ctx = ctx_all[np.clip(np.round(t * 100).astype(int), 0, len(ctx_all) - 1)]
            ok = (t >= a + 0.2) & (t <= b - 0.3) & (sal > 1.0) & (f0 > 7)
            for i in np.flatnonzero(ok):
                rows.append((r, int(t[i] * SR), f0[i], sl[i], ctx[i, 0], ctx[i, 1]))
        self.rows = np.array(rows, dtype=np.float64)  # rec, sample, f0, slope, wind, loud
        self.key = np.stack([np.log2(self.rows[:, 2]), W_SLOPE * self.rows[:, 3],
                             W_CTX * self.rows[:, 4], W_CTX * self.rows[:, 5]], 1)
        self.tree = cKDTree(self.key)
        # next-frame index for continuity: same recording, +HOP samples (frames are 10 ms = 480 samples apart)
        self.by_pos = {(int(row[0]), int(row[1])): i for i, row in enumerate(self.rows)}

    def minutes(self):
        return len(self.rows) * 0.01 / 60


def plan(bank, f0_target, slope_target, ctx_target):
    """Viterbi grain choice per output hop. Targets at hop rate. Returns bank row indices."""
    T = len(f0_target)
    q = np.stack([np.log2(np.maximum(f0_target, 10)), W_SLOPE * slope_target,
                  W_CTX * ctx_target[:, 0], W_CTX * ctx_target[:, 1]], 1)
    dist, cand = bank.tree.query(q, k=N_CAND)
    cost = dist[0].copy()
    back = np.zeros((T, N_CAND), int)
    for t in range(1, T):
        prev = cand[t - 1]
        # continuation: candidate c at t continues p at t-1 if same rec and sample = p.sample + HOP
        nxt = {}
        for pi, p in enumerate(prev):
            r, s = int(bank.rows[p, 0]), int(bank.rows[p, 1])
            j = bank.by_pos.get((r, s + HOP))
            if j is not None:
                nxt[j] = pi
        best_prev = int(cost.argmin())
        new = np.empty(N_CAND)
        for ci, c in enumerate(cand[t]):
            jump = cost[best_prev] + JUMP_COST
            pi = nxt.get(int(c))
            if pi is not None and cost[pi] < jump:
                new[ci], back[t, ci] = cost[pi], pi
            else:
                new[ci], back[t, ci] = jump, best_prev
            new[ci] += dist[t, ci]
        cost = new
    path = np.empty(T, int)
    k = int(cost.argmin())
    for t in range(T - 1, -1, -1):
        path[t] = cand[t, k]
        k = back[t, k]
    return path


def engine_gate(audible, n_out, fade_s=0.3, thresh=0.5):
    """P(engine audible) per 10 ms frame -> smooth 0..1 gain per sample (hysteresis-free,
    median-filtered over 0.5 s so it can't chatter, then faded)."""
    g = (signal.medfilt(audible, 51) > thresh).astype(np.float64)
    k = int(fade_s * 100)
    g = np.convolve(g, np.ones(k) / k, "same")
    return np.interp(np.arange(n_out) / SR, np.arange(len(g)) * 0.01, g).astype(np.float32)


def render(bank, f0_frames, gopro, n_out, smooth=True):
    """f0_frames: target f0 per 10 ms frame centred at j*10 ms; gopro: the input audio
    (for wind/loudness context). Returns audio of n_out samples."""
    if smooth:
        f0_frames = smooth_f0(f0_frames)
    centers = np.arange(0, n_out + HOP, HOP)
    tf = np.arange(len(f0_frames)) * 0.01
    f0h = np.interp(centers / SR, tf, f0_frames)
    slh = np.interp(centers / SR, tf, slope(f0_frames))
    ctx = gopro_context(gopro, len(f0_frames))
    ctxh = np.stack([np.interp(centers / SR, tf, ctx[:, k]) for k in range(2)], 1)
    path = plan(bank, f0h, slh, ctxh)
    win = np.hanning(GRAIN + 1)[:GRAIN]
    out = np.zeros(n_out + 2 * GRAIN)
    prev = None
    jumps = 0
    for t, (row, c) in enumerate(zip(path, centers)):
        r, s, f0s = int(bank.rows[row, 0]), int(bank.rows[row, 1]), bank.rows[row, 2]
        x = bank.audio[r]
        rate = f0h[t] / f0s  # read faster -> higher pitch
        o = c - HOP + GRAIN // 2  # output start of this grain (out is offset by GRAIN/2)
        start = s - int(HOP * rate)
        cont = prev is not None and int(bank.rows[prev, 0]) == r and int(bank.rows[prev, 1]) + HOP == s
        if not cont and prev is not None:
            jumps += 1
            # WSOLA: shift source start within +- half an engine cycle to match the overlap region
            per = int(SR / max(f0s, 15))
            ref = out[o : o + HOP]
            best, best_d = -np.inf, 0
            for d in range(-per // 2, per // 2 + 1, 8):
                seg = x[max(start + d, 0) : max(start + d, 0) + int(HOP * rate)]
                if len(seg) < 16:
                    continue
                seg = np.interp(np.arange(HOP) * rate, np.arange(len(seg)), seg)
                cc = np.dot(ref, seg * win[:HOP]) / (np.linalg.norm(seg) + 1e-9)
                if cc > best:
                    best, best_d = cc, d
            start += best_d
        src = x[max(start, 0) : max(start, 0) + int(np.ceil(GRAIN * rate)) + 2]
        g = np.interp(np.arange(GRAIN) * rate, np.arange(len(src)), src) if len(src) > 2 else np.zeros(GRAIN)
        out[o : o + GRAIN] += g * win
        prev = row
    y = out[GRAIN // 2 : GRAIN // 2 + n_out]
    return y.astype(np.float32), {"jumps": jumps, "hops": len(path)}
