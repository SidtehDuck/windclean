"""Pick the physics-prior strength: accuracy vs the true RPM against twitchiness, on the cached test spans.

twitch = total variation of the RPM slope (oct/s, on a 50 ms grid) per second: how much the throttle
'wiggles'. Real rides (the jacket-mic labels) set the reference.
usage: calib_physics.py [lam ...]
"""
import sys
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windclean.data import make_splits
from windclean.granular import smooth_f0
from windclean.physics import rpm_prior


def twitch(f0):
    lf = np.log2(np.maximum(f0, 5))[::5]
    sl = np.diff(lf) / 0.05
    return float(np.abs(np.diff(sl)).sum() / (len(lf) * 0.05))


def acc(f0, ref, ok):
    e = np.abs(np.log2(f0[ok] / ref[ok])) * 1200
    return float(np.median(e)), float(np.mean(e < 100))


lams = [float(v) for v in sys.argv[1:]] or [0.1, 0.3, 0.6, 1.2, 2.5]
for s in make_splits(str(ROOT / "data/aligned")):
    fn = ROOT / f"runs/night_cache/{s['name']}.npz"
    if not fn.exists():
        continue
    z = np.load(fn); f0_tr, on = z["f0"], z["on"]
    lab = np.load(ROOT / f"data/aligned/{s['name']}_f0.npz")
    fine = np.load(ROOT / f"data/aligned/{s['name']}_f0fine.npy")
    i0 = int(round((s["test"][0] - 0.256) * 100)); n = len(f0_tr)
    ref, ok = fine[i0 : i0 + n], (lab["sal"][i0 : i0 + n] > 1.0) & on[: len(fine[i0 : i0 + n])]
    m = min(len(ref), n); ref, ok = ref[:m], ok[:m]
    ref_s = smooth_f0(ref)
    rows = [("true(smoothed)", ref_s[:m]), ("tracked raw", f0_tr[:m]), ("smooth_f0", smooth_f0(f0_tr)[:m])]
    rows += [(f"physics lam={l}", rpm_prior(f0_tr, lam=l)[:m]) for l in lams]
    print(f"{s['name']} ({m / 100:.0f}s, true twitch {twitch(ref_s):.1f})")
    for nm, f in rows:
        med, w = acc(f, ref, ok)
        print(f"   {nm:18s} err med {med:5.1f}c  within100 {w:4.0%}  twitch {twitch(f):6.1f}")
