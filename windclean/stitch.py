"""Long-run varispeed stitching of real exhaust recordings (replaces 50 ms granular).

Instead of picking a new grain every 50 ms, ride one stretch of a real recording
for as long as possible, resampling it continuously (varispeed, like a tape) so
its slow pitch contour follows the target RPM:

    source read rate r(t) = f0_target(t) / f0_source(read position)

Both f0 curves are smoothed (~0.3 s), so only the slow contour is warped and the
recording keeps its own natural cycle-to-cycle texture. A run ends when the rate
would leave +-RMAX octaves (the source's throttle no longer fits) or the source
runs out of reliably labelled audio. The next run is chosen by simulating ~60
candidates forward and keeping the one that fits longest with the least warping.
Joins: ~250 ms crossfade, new run shifted by up to half an engine cycle for best
correlation, crossfade law adapted to that correlation (equal-power when
uncorrelated, equal-gain when in phase), new run level-matched to the old one at
the join and eased back to its natural level over ~2 s.
"""
import numpy as np
from scipy import signal
from scipy.spatial import cKDTree

from .audio import SR

LABEL_T0 = 0.256
FR = 480  # samples per 10 ms frame
RMAX = 0.25  # octaves of varispeed that's free-ish (~ +-19 %)
RMAX_HARD = 0.25  # absolute bend limit; 0.4 (bend instead of loop) made the output duller in v4
W_OVERBEND = 3.0  # per-frame penalty per 0.15 oct beyond RMAX
START_MAX = 0.06  # octaves: new runs start close to the target pitch (wider starts pull in duller material, Sid preferred v3)
CAND_OFFSETS = (0.0,)  # query offsets (oct) for candidates; wider (+-0.12, 0.25) made the XPulse output duller
FADE = 25  # frames (250 ms) crossfade
LMAX = 800  # frames: runs longer than 8 s all score the same
N_CAND = 64
W_SLOPE = 0.15
GAIN_EASE = 200  # frames to ease a level-matched run back to its natural level
MAX_GAIN_DB = 6.0
MIN_RUN = 40  # frames: never cut faster than this; if the target outruns the varispeed limit, the rate saturates
REUSE_S = 10.0  # don't replay source heard in the last 10 s of output (audible looping)
W_REUSE = 0.2  # per-frame penalty for replaying source heard in the last REUSE_S; 0.5-3 pulled in duller material (v4, Sid)
W_LOAD = 1.0  # per-frame penalty for throttle-state mismatch (accelerating vs cruising vs rolling off)
LOAD_SCALE = 0.15  # oct/s: slopes beyond this count as clearly on / off throttle
W_STEADY = 0.1  # per-frame penalty per cent of source throttle wobble, scaled by how blind the GoPro is (steady= in render)
W_TERRAIN = 1.0  # per-frame penalty per unit of terrain mismatch (0 tarmac .. 1 off-road): trail throttle texture comes from trail sources (v10)


def load_state(slope):
    """Soft throttle state from the RPM slope: ~+1 pulling, ~0 cruising, ~-1 rolling off."""
    return np.tanh(np.asarray(slope) / LOAD_SCALE)


def smooth_log_f0(f0, ok, win=31):
    """log2 f0 with unreliable frames interpolated over, then savgol-smoothed (~0.3 s)."""
    lf = np.log2(np.maximum(f0, 5.0)).astype(np.float64)
    idx = np.arange(len(lf))
    if ok.sum() >= 2:
        lf = np.interp(idx, idx[ok], lf[ok])
    if len(lf) > win:
        lf = signal.savgol_filter(signal.medfilt(lf, 9), win, 2)
    return lf


class Bank:
    """Concatenated frame tables of clean recordings. recordings: list of
    (clean48k, f0_frames, sal_frames, (t_start, t_end)[, terrain_frames]); frame i is centred at i*10 ms + LABEL_T0.
    terrain (optional, 0 tarmac .. 1 off-road, from that ride's GoPro accelerometer) defaults to tarmac."""

    def __init__(self, recordings, sal_min=1.0):
        self.audio, lf_all, ride_all, rec_all, pos_all, terr_all = [], [], [], [], [], []
        for r, (x, f0, sal, (a, b), *terr) in enumerate(recordings):
            self.audio.append(np.asarray(x, np.float32))
            n = min(len(f0), int((len(x) / SR - LABEL_T0) * 100) - 2)
            f0, sal = f0[:n], sal[:n]
            t = np.arange(n) * 0.01 + LABEL_T0
            ok = (sal > sal_min) & (f0 > 7)
            lf = smooth_log_f0(f0, ok)
            # rideable: inside the span, mostly reliable labels nearby, and no implausible pitch jumps
            dens = np.convolve(ok.astype(float), np.ones(51) / 51, "same")
            jump = np.abs(np.diff(lf, prepend=lf[0])) > 0.04  # > 4 oct/s even after smoothing: label error
            jump = np.convolve(jump.astype(float), np.ones(21), "same") > 0
            ride = (t >= a + 0.3) & (t <= b - 0.5) & (dens > 0.6) & ~jump
            ride[-1] = False  # every recording ends with a wall, so runs can't cross into the next
            lf_all.append(lf); ride_all.append(ride); rec_all.append(np.full(n, r)); pos_all.append(np.arange(n))
            tr = np.zeros(n) if not terr else np.asarray(terr[0], float)[:n]
            terr_all.append(np.pad(tr, (0, n - len(tr)), mode="edge") if len(tr) else np.zeros(n))
        self.lf = np.concatenate(lf_all)
        self.ride = np.concatenate(ride_all)
        self.rec = np.concatenate(rec_all)
        self.pos = np.concatenate(pos_all)
        self.terrain = np.concatenate(terr_all)
        self.slope = np.gradient(signal.savgol_filter(self.lf, 51, 2), 0.01)
        # throttle wobble: 0.3-2 s pitch movement around the slow trend (cents, 1 s mean). Varispeed cancels the
        # pitch but not the on/off-throttle timbre that comes with it, so wobbly sources make steady riding twitchy.
        wob = 1200 * np.abs(signal.savgol_filter(self.lf, 31, 2) - signal.savgol_filter(self.lf, 201, 2))
        self.wobble = np.convolve(wob, np.ones(101) / 101, "same")
        self.idx = np.flatnonzero(self.ride)
        self.tree = cKDTree(np.stack([self.lf[self.idx], W_SLOPE * self.slope[self.idx]], 1))

    def f0_max(self, margin=1.15):
        """Highest pitch this bike plausibly reaches: its bank's 99.5th percentile, plus a margin."""
        return float(2 ** np.percentile(self.lf[self.idx], 99.5)) * margin

    def minutes(self):
        return len(self.idx) / 6000


def _simulate(bank, lf_tgt, k0, starts, n_max, ld_tgt=None, recent=None, steady=None, terrain=None):
    """Ride each candidate start (global bank frame, float) from output frame k0.
    Returns (frames rideable, warp penalty, positions[n_cand, n_steps])."""
    c = len(starts)
    p = starts.astype(np.float64).copy()
    alive = np.ones(c, bool)
    src_alive = np.ones(c, bool)
    src_len = np.zeros(c, int)
    length = np.zeros(c, int)
    warp = np.zeros(c)
    load_err = np.zeros(c)
    reuse = np.zeros(c)
    wobble = np.zeros(c)
    terr_err = np.zeros(c)
    steps = min(n_max, len(lf_tgt) - k0)
    pos = np.zeros((c, max(steps, 1)))
    N = len(bank.lf)
    for j in range(steps):
        i = np.clip(p.astype(int), 0, N - 2)
        fr = p - i
        lf_src = (1 - fr) * bank.lf[i] + fr * bank.lf[i + 1]
        d = lf_tgt[k0 + j] - lf_src  # log2 rate
        src_ok = bank.ride[i] & bank.ride[i + 1]
        src_alive &= src_ok
        src_len += src_alive
        alive &= src_ok & (np.abs(d) < RMAX_HARD)
        pos[:, j] = p
        length += alive
        warp += np.where(alive, np.abs(d) + RMAX / 0.5 * W_OVERBEND * np.maximum(np.abs(d) - RMAX, 0) / 0.15, 0)
        if recent is not None:
            reuse += alive & recent[i]
        if steady is not None:
            wobble += np.where(alive, bank.wobble[i] * steady[k0 + j], 0)
        if terrain is not None:
            terr_err += np.where(alive, np.abs(bank.terrain[i] - terrain[k0 + j]), 0)
        if ld_tgt is not None:
            ld_src = load_state((1 - fr) * bank.slope[i] + fr * bank.slope[i + 1])
            load_err += np.where(alive, np.abs(ld_src - ld_tgt[k0 + j]), 0)
        p = p + 2.0 ** np.clip(d, -RMAX_HARD, RMAX_HARD)  # saturated varispeed past the fit (used for MIN_RUN only)
    return length, warp, pos, src_len, load_err, reuse, wobble, terr_err


def plan(bank, f0_target, seed=0, steady=None, terrain=None):
    """f0_target per 10 ms output frame (centred at k*10 ms). Returns a list of runs:
    dict(k0, k1, pos) where pos[j] is the global bank frame (float) at output frame k0+j,
    covering k0 .. k1+FADE (the tail overlaps the next run's fade-in)."""
    lf_tgt = np.log2(np.maximum(f0_target, 5.0))
    sl_tgt = np.gradient(signal.savgol_filter(lf_tgt, 51, 2) if len(lf_tgt) > 51 else lf_tgt, 0.01)
    T = len(lf_tgt)
    ld_tgt = load_state(sl_tgt)
    runs = []
    last_used = np.full(len(bank.lf), -1e9)  # output frame at which each bank frame was last played
    k = 0
    while k < T:
        cand = np.unique(np.concatenate([np.atleast_1d(bank.tree.query([lf_tgt[k] + o, W_SLOPE * sl_tgt[k]],
                                                                         k=min(N_CAND, len(bank.idx)))[1]) for o in CAND_OFFSETS]))
        starts = bank.idx[cand].astype(float)
        close = np.abs(bank.lf[starts.astype(int)] - lf_tgt[k]) < START_MAX
        starts = starts[close] if close.any() else starts[np.argsort(np.abs(bank.lf[starts.astype(int)] - lf_tgt[k]))[:8]]
        recent = (k - last_used) < REUSE_S * 100
        length, warp, pos, src_len, load_err, reuse, wobble, terr_err = _simulate(bank, lf_tgt, k, starts, LMAX + FADE, ld_tgt,
                                                                                  recent, steady, terrain)
        score = (np.minimum(length, LMAX) - 0.5 * warp / RMAX - W_LOAD * load_err - W_REUSE * reuse - W_STEADY * wobble
                 - W_TERRAIN * terr_err)
        score[src_len < min(MIN_RUN + FADE, T - k)] -= 1e4  # would run off the end of its source audio
        best = int(np.argmax(score))
        L = max(int(length[best]), 1)
        if k + L >= T:  # rides to the end
            k1 = T
        else:  # end early enough that the fade-out still has real audio under it
            k1 = k + max(L - FADE, MIN_RUN)
        n_keep = min(k1 + FADE, T) - k
        p = pos[best, :n_keep]
        if len(p) < n_keep:  # ran out during the fade tail: extend at the last rate (a few frames past the label wall)
            p = np.concatenate([p, p[-1] + np.arange(1, n_keep - len(p) + 1)])
        r0 = int(bank.rec[int(p[0])])
        runs.append(dict(k0=k, k1=k1, pos=p, rec=r0, load_err=float(load_err[best]), fit=int(length[best])))
        used = np.clip(p[: k1 - k].astype(int), 0, len(last_used) - 1)
        last_used[used] = k + np.arange(len(used))
        k = k1
    return runs


def loop_fraction(runs, window_s=REUSE_S):
    """Fraction of output time spent replaying source audio already played in the last window_s seconds."""
    last, rep, tot = {}, 0, 0
    for r in runs:
        for j, g in enumerate(r["pos"][: r["k1"] - r["k0"]].astype(int)):
            k = r["k0"] + j
            if g in last and k - last[g] < window_s * 100:
                rep += 1
            last[g] = k
            tot += 1
    return rep / max(tot, 1)


def _read(x, s):
    """Catmull-Rom cubic read of x at fractional sample positions s."""
    i = np.floor(s).astype(np.int64)
    f = (s - i).astype(np.float32)
    i = np.clip(i, 1, len(x) - 3)
    y0, y1, y2, y3 = x[i - 1], x[i], x[i + 1], x[i + 2]
    return y1 + 0.5 * f * (y2 - y0 + f * (2 * y0 - 5 * y1 + 4 * y2 - y3 + f * (3 * (y1 - y2) + y3 - y0)))


def _run_audio(bank, run, delta=0.0):
    """Audio of one run (k0 .. k0+len(pos)) at 48 kHz, read position shifted by delta samples."""
    p = run["pos"]
    rec = run["rec"]
    off = np.searchsorted(bank.rec, rec)  # first global frame of this recording
    src_t = (p - off) * 0.01 + LABEL_T0  # seconds in the recording at each output frame centre
    n = len(p) * FR
    # output frame j is centred at (k0 + j)*10 ms; interpolate source time per output sample
    tj = np.arange(len(p)) * FR
    ts = np.interp(np.arange(n) - FR / 2, tj, src_t * SR, left=None, right=None)
    if len(p) > 1:  # extrapolate the edges at the edge rate
        r0 = (src_t[1] - src_t[0]) * SR / FR
        ts[: FR // 2] = src_t[0] * SR + (np.arange(FR // 2) - FR / 2) * r0
    return _read(bank.audio[rec], ts + delta)


DEFORMANT_LIFTER = 240  # cepstral cut (samples, 5 ms at 48 kHz): envelope detail ~200 Hz, smoother than any harmonic spacing
DEFORMANT_MAX_DB = 6.0


def deformant(y, rate, chunk_s=30.0):
    """Undo the resonance shift of varispeed. Reading a recording at rate r moves its spectral
    envelope (exhaust/pipe resonances) up by r along with the harmonics; a real engine's
    resonances stay put as RPM changes. Per 10 ms frame: cepstrally smoothed log envelope E,
    gain = E(f*r) - E(f) (envelope moved back down), harmonics untouched. rate: per output frame."""
    n_fft, hop = 4096, FR
    win = np.hanning(n_fft + 1)[:n_fft].astype(np.float32)
    f_bins = np.arange(n_fft // 2 + 1, dtype=np.float64)
    lifter = np.zeros(n_fft); lifter[:DEFORMANT_LIFTER] = 1; lifter[-DEFORMANT_LIFTER + 1:] = 1
    out = np.zeros(len(y) + n_fft, np.float64)
    wsum = np.zeros(len(y) + n_fft, np.float64)
    yp = np.concatenate([np.zeros(n_fft // 2, np.float32), y, np.zeros(n_fft, np.float32)])
    starts = np.arange(0, len(y), hop)
    step = int(chunk_s * SR / hop)
    for c0 in range(0, len(starts), step):
        st = starts[c0 : c0 + step]
        F = np.fft.rfft(np.stack([yp[a : a + n_fft] for a in st]) * win, axis=1)
        L = np.log(np.abs(F) + 1e-9)
        cep = np.fft.irfft(L, n=n_fft, axis=1)  # real cepstrum of the log magnitude
        E = np.fft.rfft(cep * lifter[None], axis=1).real  # smoothed log envelope
        r = np.interp(st / hop, np.arange(len(rate)), rate)
        G = np.empty_like(E)
        for i in range(len(st)):
            G[i] = np.interp(np.minimum(f_bins * r[i], f_bins[-1]), f_bins, E[i]) - E[i]
        G = np.clip(G, -DEFORMANT_MAX_DB / 8.686, DEFORMANT_MAX_DB / 8.686)
        frames = np.fft.irfft(F * np.exp(G), n=n_fft, axis=1) * win
        for i, a in enumerate(st):
            out[a : a + n_fft] += frames[i]
            wsum[a : a + n_fft] += win ** 2
    out = out[n_fft // 2 : n_fft // 2 + len(y)] / np.maximum(wsum[n_fft // 2 : n_fft // 2 + len(y)], 1e-3)
    return out.astype(np.float32)


def render(bank, f0_target, n_out, return_runs=False, fix_formants=True, steady=None, terrain=None):
    """Render n_out samples following f0_target (per 10 ms frame centred at k*10 ms).
    steady (0..1 per frame, optional): how strongly to prefer steady source stretches there; use 1 - the
    GoPro's engine evidence, so blind stretches assume smooth riding instead of borrowing twitchy throttle.
    terrain (0..1 per frame, optional): the ride's roughness; sources from matching terrain are preferred."""
    T = int(np.ceil(n_out / FR)) + 1
    f0 = np.interp(np.arange(T), np.arange(len(f0_target)), f0_target)
    st = None if steady is None else np.interp(np.arange(T + LMAX + FADE), np.arange(len(steady)), steady)
    tr = None if terrain is None else np.interp(np.arange(T + LMAX + FADE), np.arange(len(terrain)), terrain)
    runs = plan(bank, f0, steady=st, terrain=tr)
    out = np.zeros(T * FR + FADE * FR + SR)
    fl = FADE * FR
    u = (np.arange(fl) + 0.5) / fl
    a0, b0 = np.cos(np.pi * u / 2), np.sin(np.pi * u / 2)
    info = dict(runs=len(runs), rho=[], gain_db=[])
    rate = np.ones(T + FADE + 2)
    for j, run in enumerate(runs):
        o = run["k0"] * FR
        p = run["pos"]
        if len(p) < FADE + 2:  # short final run: extend at its last rate so the fade has audio under it
            step = p[-1] - p[-2] if len(p) > 1 else 1.0
            run["pos"] = np.concatenate([p, p[-1] + step * np.arange(1, FADE + 3 - len(p))])
        k_from = run["k0"] + (FADE // 2 if j > 0 else 0)  # the new run dominates from mid-fade
        dp = np.diff(run["pos"])
        rate[k_from : run["k0"] + len(dp)] = dp[k_from - run["k0"] :][: len(rate) - k_from]
        y = _run_audio(bank, run)
        if j == 0:
            out[o : o + len(y)] += y
            continue
        ref = out[o : o + fl].copy()  # old run's tail (full gain) under this fade
        lf = np.interp(run["pos"][0], np.arange(len(bank.lf)), bank.lf)
        per = int(SR / max(2 ** lf, 8))
        best, best_d, best_rho = -np.inf, 0, 0.0
        # alignment search on a cheap short read
        seg_pos = dict(pos=run["pos"][: FADE + 2], rec=run["rec"])
        for d in range(-per // 2, per // 2 + 1, max(per // 48, 4)):
            yy = _run_audio(bank, seg_pos, d)[:fl]
            rho = np.dot(ref, yy) / (np.linalg.norm(ref) * np.linalg.norm(yy) + 1e-9)
            if rho > best:
                best, best_d, best_rho = rho, d, rho
        y = _run_audio(bank, run, best_d)
        rms_old = np.sqrt(np.mean(ref ** 2)) + 1e-9
        rms_new = np.sqrt(np.mean(y[:fl] ** 2)) + 1e-9
        g_db = float(np.clip(20 * np.log10(rms_old / rms_new), -MAX_GAIN_DB, MAX_GAIN_DB))
        ease = np.ones(len(y))
        m = min(len(y), fl + GAIN_EASE * FR)
        ease[:m] = 10 ** (g_db / 20 * np.clip(1 - (np.arange(m) - fl) / (GAIN_EASE * FR), 0, 1))
        y = y * ease
        rho = float(np.clip(best_rho, 0, 1))
        s = np.sqrt(a0 ** 2 + b0 ** 2 + 2 * rho * a0 * b0)
        out[o : o + fl] = ref * a0 / s + y[:fl] * b0 / s
        out[o + fl : o + len(y)] = y[fl:]  # old tail ends at the fade end; this overwrites nothing else
        info["rho"].append(rho); info["gain_db"].append(g_db)
    y = out[:n_out].astype(np.float32)
    if fix_formants:
        y = deformant(y, rate[:T])
    info["rate_p5_p95"] = [float(v) for v in np.percentile(rate[:T], [5, 95])]
    info["cuts_per_s"] = (len(runs) - 1) / (n_out / SR)
    info["mean_run_s"] = n_out / SR / len(runs)
    info["loop_frac"] = loop_fraction(runs)
    info["load_mismatch"] = sum(r["load_err"] for r in runs) / max(sum(r["fit"] for r in runs), 1)
    if return_runs:
        info["plan"] = runs
    return y, info
