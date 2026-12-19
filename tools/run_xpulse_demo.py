"""XPulse demo: grain bank from the Anini jacket memos, full pipeline on GX010455 (no jacket coverage).

usage: run_xpulse_demo.py OUT_DIR TRACKER_CKPT [xpulse|sunset]
  xpulse: grains from the (windy) Anini jacket memos; sunset: the clean Scrambler bank (train spans).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windclean import pitch
from windclean.audio import SR, load_any, norm_gain
from windclean.gate import engine_state, gate_curve, imu_motion_db
from windclean.granular import GrainBank, render
from windclean.tracker import Tracker, track_file

out, ckpt = Path(sys.argv[1]), sys.argv[2]
which = sys.argv[3] if len(sys.argv) > 3 else "xpulse"
out.mkdir(parents=True, exist_ok=True)
recs = []
if which == "sunset":
    from windclean.data import load_pairs, make_splits
    splits = [s for s in make_splits("data/aligned") if s["ride"] == "sunset"]
    data = load_pairs("data/aligned", splits)
    for s in splits:
        z = np.load(f"data/aligned/{s['name']}_f0.npz")
        recs.append((data[s["name"]][1], data[s["name"]][0], np.load(f"data/aligned/{s['name']}_f0fine.npy"), z["sal"], tuple(s["train"])))
for memo in ([] if which == "sunset" else ("data/raw/anini/Voice 251014_082225.m4a", "data/raw/anini/Voice 251014_085343.m4a")):
    x = load_any(memo); x = x * norm_gain(x)
    f0, sal, _ = pitch.track(x)
    times = np.arange(len(f0)) * 0.01 + 0.256
    fine = pitch.refine(x, f0, times)
    recs.append((x, None, fine, sal, (0.0, len(x) / SR)))
    print(f"{Path(memo).name}: {len(x) / SR:.0f}s, f0 p5/50/95 " + "/".join(f"{v:.1f}" for v in np.percentile(fine[sal > 1.0], [5, 50, 95])) + f" Hz, confident {np.mean(sal > 1.0):.0%}", flush=True)
bank = GrainBank(recs)
print(f"{which} bank: {bank.minutes():.1f} min of usable grains", flush=True)

gp = load_any("data/raw/anini/day_GX010455.m4a"); gp = gp * norm_gain(gp); n = len(gp)
tr = Tracker().cuda().eval(); tr.load_state_dict(torch.load(ckpt)["model"])
f0, _, _ = track_file(tr, gp, "cuda")
motion = imu_motion_db("data/raw/gpmf/GX010455.gpmf", n / SR, len(f0))
on, f0, moving = engine_state(gp, motion, f0)
gate = gate_curve(on, n)
y, info = render(bank, f0, gp, n)
bed = gp * (np.std(y) / (np.std(gp) + 1e-9))
y = gate * y + (1 - gate) * bed
print(f"GX010455: {n / SR:.0f}s, engine on {on.mean():.0%} (moving {moving.mean():.0%}), source jumps {info['jumps']}/{info['hops']}", flush=True)
norm = lambda z: (0.5 * z / max(np.abs(z).max(), 1e-6)).astype(np.float32)
sf.write(out / "0_input_gopro.wav", norm(gp), SR, subtype="PCM_24")
sf.write(out / "1_xpulse_granular.wav", norm(y), SR, subtype="PCM_24")
sf.write(out / "LR_input_vs_output.wav", np.stack([norm(gp), norm(y)], 1), SR, subtype="PCM_24")
fig, ax = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
for a, (z, lab) in zip(ax[:2], ((gp, "GoPro input"), (y, "XPulse granular output"))):
    f, t, S = signal.stft(z, SR, nperseg=8192, noverlap=8192 - 2400); m = f <= 1500
    L = 20 * np.log10(np.abs(S[m]) + 1e-9)
    a.pcolormesh(t, f[m], L, vmin=L.max() - 70, vmax=L.max(), shading="auto", cmap="magma"); a.set_title(lab)
tt = np.arange(len(f0)) * 0.01
ax[2].plot(tt, f0, lw=0.7, label="tracked f0 (Hz)"); ax[2].plot(tt, on * 10, lw=0.7, label="engine on (x10)")
ax[2].legend(); ax[2].set_xlabel("s")
plt.tight_layout(); plt.savefig(out / "overview.jpg", dpi=50)
