"""Pick the ambience layer gain on the val spans (true RPM, so only the layer varies).

Metric per band (150-4800 Hz, octaves, 100 ms frames): correlation over time of the output's band
energy with the jacket mic's (do real events line up?) and mean |dB| difference (level/tonal match).
usage: calib_ambience.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windclean import stitch
from windclean.ambience import ambience
from windclean.audio import SR
from windclean.baselines import fit_match_eq
from windclean.data import load_pairs, make_splits
from windclean.granular import smooth_f0

EDGES = [150, 300, 600, 1200, 2400, 4800]


def bands(x):
    f, _, S = signal.stft(x, SR, nperseg=4800, noverlap=0)
    P = np.abs(S) ** 2
    return np.stack([10 * np.log10(P[(f >= lo) & (f < hi)].sum(0) + 1e-10) for lo, hi in zip(EDGES[:-1], EDGES[1:])])


splits = make_splits(str(ROOT / "data/aligned"))
data = load_pairs(str(ROOT / "data/aligned"), splits)
eq = fit_match_eq(data, splits)
labels = {s["name"]: np.load(ROOT / f"data/aligned/{s['name']}_f0.npz") for s in splits}
fine = {s["name"]: np.load(ROOT / f"data/aligned/{s['name']}_f0fine.npy") for s in splits}
res = {}
for ride in sorted({s["ride"] for s in splits}):
    bank = stitch.Bank([(data[s["name"]][1], fine[s["name"]], labels[s["name"]]["sal"], tuple(s["train"])) for s in splits if s["ride"] == ride])
    for s in [s for s in splits if s["ride"] == ride]:
        a, b = (int(t * SR) for t in s["val"]); n = b - a
        wind, clean = data[s["name"]]
        i0 = int(round((a / SR - stitch.LABEL_T0) * 100))
        y, _ = stitch.render(bank, smooth_f0(fine[s["name"]][i0 : i0 + n // 480 + 1]), n)
        amb = ambience(wind[a:b], eq, 0.0)
        B_t = bands(clean[a:b])
        for g in (None, -18, -12, -9, -6, -3, 0):
            z = y if g is None else y + amb * 10 ** (g / 20)
            B = bands(z)
            corr = np.mean([np.corrcoef(B[k], B_t[k])[0, 1] for k in range(len(B))])
            err = np.mean(np.abs(B - B_t))
            res.setdefault(g, []).append((corr, err))
print("gain dB   band corr (higher = real events line up)   level err dB (lower)")
for g, v in res.items():
    v = np.array(v)
    print(f"{'off' if g is None else g:>6}   {v[:, 0].mean():.3f}  per clip {np.round(v[:, 0], 2)}   {v[:, 1].mean():.2f}")
