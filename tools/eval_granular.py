"""Render granular exhaust on the test spans and compare with the jacket mic.

usage: eval_granular.py OUT_DIR TRACKER_CKPT
Per clip: 0_input, 1_granular_tracked (tracker RPM from GoPro audio), 2_granular_true_rpm (ceiling),
9_target_clean, LR_target_vs_granular, plus spectrograms.png.
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windclean.audio import SR
from windclean.data import load_pairs, make_splits
from windclean.gate import engine_state, gate_curve, imu_motion_db
from windclean.granular import GrainBank, LABEL_T0, render
from windclean.tracker import Tracker, track_file

out, ckpt = Path(sys.argv[1]), sys.argv[2]
out.mkdir(parents=True, exist_ok=True)
splits = make_splits("data/aligned")
data = load_pairs("data/aligned", splits)
labels = {s["name"]: np.load(f"data/aligned/{s['name']}_f0.npz") for s in splits}
banks = {}
for ride in sorted({s["ride"] for s in splits}):
    fine = lambda n: np.load(f"data/aligned/{n}_f0fine.npy") if Path(f"data/aligned/{n}_f0fine.npy").exists() else labels[n]["f0"]
    recs = [(data[s["name"]][1], data[s["name"]][0], fine(s["name"]), labels[s["name"]]["sal"], tuple(s["train"]))
            for s in splits if s["ride"] == ride]
    banks[ride] = GrainBank(recs)
    print(f"bank {ride}: {banks[ride].minutes():.1f} min of usable grains", flush=True)
tr = Tracker().cuda().eval(); tr.load_state_dict(torch.load(ckpt)["model"])
norm = lambda z: (0.5 * z / max(np.abs(z).max(), 1e-6)).astype(np.float32)
fig, ax = plt.subplots(len(splits), 3, figsize=(18, 3 * len(splits)))
for i, s in enumerate(splits):
    a, b = (int(t * SR) for t in s["test"]); n = b - a
    wind, clean = data[s["name"]]
    f0_tr, _, _ = track_file(tr, wind[a:b], "cuda")
    clip = s["name"].split("_", 1)[1]
    dur = sf.info(f"data/aligned/{s['name']}_wind.wav").duration  # full clip, not the usable-trimmed array
    motion = imu_motion_db(f"data/raw/gpmf/{clip}.gpmf", dur, int(dur * 100) + 1)
    motion = motion[int(a / SR * 100) : int(a / SR * 100) + len(f0_tr)]
    on, f0_tr, moving = engine_state(wind[a:b], motion, f0_tr)
    gate = gate_curve(on, n)
    print(f"  moving {moving.mean():.0%}, idling {(on & ~moving).mean():.0%}, engine off {(~on).mean():.0%}", flush=True)
    i0 = int(round((a / SR - LABEL_T0) * 100)); f0_true = labels[s["name"]]["f0"][i0 : i0 + len(f0_tr)]
    t0 = time.time()
    y_tr, info = render(banks[s["ride"]], f0_tr, wind[a:b], n)
    # engine off / not ours: fade the synth out and let the real ambience through
    bed = wind[a:b] * (np.std(y_tr) / (np.std(wind[a:b]) + 1e-9))  # stopped => no wind, GoPro audio is real ambience
    y_tr = gate * y_tr + (1 - gate) * bed
    print(f"  engine gate open {gate.mean():.0%} of the span", flush=True)
    y_true, _ = render(banks[s["ride"]], f0_true, wind[a:b], n, smooth=False)
    d = out / s["name"]; d.mkdir(exist_ok=True)
    tgt = clean[a:b]
    for nm, z in (("0_input", wind[a:b]), ("1_granular_tracked", y_tr), ("2_granular_true_rpm", y_true), ("9_target_clean", tgt)):
        sf.write(d / f"{nm}.wav", norm(z), SR, subtype="PCM_24")
    sf.write(d / "LR_target_vs_granular.wav", np.stack([norm(tgt), norm(y_tr)], 1), SR, subtype="PCM_24")
    print(f"{s['name']}: {n / SR:.0f}s rendered in {time.time() - t0:.1f}s, source jumps {info['jumps']}/{info['hops']} hops", flush=True)
    for j, (z, lab) in enumerate(((wind[a:b], "GoPro input"), (tgt, "jacket mic (target)"), (y_tr, "granular, tracked RPM"))):
        f, t, S = signal.stft(z[: 15 * SR], SR, nperseg=8192, noverlap=8192 - 960)
        m = f <= 1500; L = 20 * np.log10(np.abs(S[m]) + 1e-9)
        ax[i, j].pcolormesh(t, f[m], L, vmin=L.max() - 70, vmax=L.max(), shading="auto", cmap="magma")
        ax[i, j].set_title(f"{s['name']}: {lab}", fontsize=9)
plt.tight_layout(); plt.savefig(out / "spectrograms.jpg", dpi=55)
