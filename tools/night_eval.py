"""Overnight eval harness: render test spans + the XPulse ride with a given renderer, write clips + metrics.

usage: night_eval.py OUT_DIR [--f0 smooth|physics] [--skip-xpulse]
Tracker f0 / engine gate per clip are cached in runs/night_cache (computed once with tracker v2).
Writes per clip: 0_input, 1_tracked, 2_true_rpm, 9_target_clean, LR_target_vs_tracked; metrics.json; spectrograms.jpg.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windclean import pitch, quality, stitch
from windclean.audio import SR, load_any, norm_gain
from windclean.data import load_pairs, make_splits
from windclean.gate import engine_state, gate_curve, imu_motion_db
from windclean.granular import smooth_f0

CKPT = Path(__import__("os").environ.get("TRACKER", ROOT / "runs/2026-12-16_tracker_v2/best.pt"))
CACHE = ROOT / ("runs/night_cache" if "TRACKER" not in __import__("os").environ else f"runs/night_cache_{CKPT.parent.name}")
MEMOS = ("data/raw/anini/Voice 251014_082225.m4a", "data/raw/anini/Voice 251014_085343.m4a")
V9 = int(__import__("os").environ.get("V9", "0"))  # 1: evidence-weighted prior + steady sources where the GoPro is blind
POCKET = {"night1", "night2", "scr18", "himmy"}  # 2026-12-17/18 rides, phone (not the jacket mic)
FAMILY = {"night1": "sunset", "night2": "sunset", "scr18": "sunset"}  # MERGE=1: same bike, so these rides share one bank
# V8=1: phone rides enter the bank tone-matched to the jacket mic (tools/prep_ride.py: <name>_clean_eq.wav) and only
# inside their usable sections (<name>_segments.json); EXCLUDE=name,name keeps pairs out of every bank.


def mic_eq(data, splits, src, dst):
    """dB gains (match-EQ grid) taking the clean mic of rides `src` to the sound of rides `dst`, +-12 dB."""
    from windclean.baselines import _psd
    psd = lambda rides: sum(_psd(data[s["name"]][1][int(s["train"][0] * SR) : int(s["train"][1] * SR)]) for s in splits if s["ride"] in rides)
    g = 10 * np.log10((psd(dst) + 1e-12) / (psd(src) + 1e-12))
    g -= np.median(g[(np.fft.rfftfreq(2 * (len(g) - 1), 1 / SR) > 100) & (np.fft.rfftfreq(2 * (len(g) - 1), 1 / SR) < 1500)])
    return np.clip(signal.medfilt(g, 31), -12, 12)


def tracked(name, wind, gpmf, a=0):
    """(f0 tracked, engine_on) per 10 ms frame, cached."""
    CACHE.mkdir(exist_ok=True)
    fn = CACHE / f"{name}.npz"
    if fn.exists() and "use" in np.load(fn):
        z = np.load(fn); return z["f0"], z["on"], z["use"]
    import torch
    from windclean.tracker import Tracker, track_file
    tr = Tracker().cuda().eval(); tr.load_state_dict(torch.load(CKPT)["model"])
    with torch.no_grad():
        f0, use, _ = track_file(tr, wind, "cuda")
    dur, full = gpmf
    motion = imu_motion_db(full, dur, int(dur * 100) + 1)[a : a + len(f0)]
    on, f0, _ = engine_state(wind, motion, f0)
    np.savez(fn, f0=f0, on=on, use=use); return f0, on, use


def target_f0(f0, mode, use=None):
    if mode == "physics":
        from windclean.physics import evidence, rpm_prior
        return rpm_prior(f0, None if use is None or V9 == 0 else evidence(use))
    return smooth_f0(f0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--f0", default="smooth"); ap.add_argument("--skip-xpulse", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    norm = lambda z: (0.5 * z / max(np.abs(z).max(), 1e-6)).astype(np.float32)
    splits = make_splits(str(ROOT / "data/aligned"))
    data = load_pairs(str(ROOT / "data/aligned"), splits)
    labels = {s["name"]: np.load(ROOT / f"data/aligned/{s['name']}_f0.npz") for s in splits}
    fine = {s["name"]: np.load(ROOT / f"data/aligned/{s['name']}_f0fine.npy") for s in splits}
    from windclean.ambience import ambience
    from windclean.baselines import fit_match_eq
    eq = fit_match_eq(data, [s for s in splits if s["ride"] not in POCKET])  # train spans, jacket-mic rides only
    (ROOT / "models").mkdir(exist_ok=True); np.save(ROOT / "models/match_eq.npy", eq)
    amb_on = __import__("os").environ.get("AMBIENCE", "1") == "1"
    env = __import__("os").environ
    merge = env.get("MERGE", "0") == "1"
    if env.get("MIC_EQ", "0") == "1":  # pocket recordings EQ'd to sound like the jacket mic
        from windclean.baselines import apply_match_eq
        g = mic_eq(data, splits, POCKET, {"sunset"})
        print("mic EQ pocket->jacket (dB, 50/100/200/500/1k/2k/4k Hz):", [round(float(g[int(f * 2 * (len(g) - 1) / SR)]), 1) for f in (50, 100, 200, 500, 1000, 2000, 4000)], flush=True)
        bank_audio = {n: (apply_match_eq(c, g) if n.split("_")[0] in POCKET else c) for n, (_, c) in data.items()}
    else:
        bank_audio = {n: c for n, (_, c) in data.items()}
    sal_bank = {n: labels[n]["sal"] for n in labels}
    if env.get("V8", "0") == "1":
        for s in splits:
            nm = s["name"]
            if s["ride"] in POCKET and (ROOT / f"data/aligned/{nm}_segments.json").exists():
                c, _ = sf.read(ROOT / f"data/aligned/{nm}_clean_eq.wav", dtype="float32")
                c = c[: len(bank_audio[nm])]; bank_audio[nm] = c * norm_gain(c)
                keep = np.zeros(len(sal_bank[nm]), bool)
                for a, b in json.loads((ROOT / f"data/aligned/{nm}_segments.json").read_text()):
                    keep[int(a * 100) : int(b * 100)] = True
                sal_bank[nm] = np.where(keep, sal_bank[nm], 0.0)
    for nm in filter(None, env.get("EXCLUDE", "").split(",")):
        sal_bank[nm] = np.zeros_like(sal_bank[nm])
    fam = lambda r: FAMILY.get(r, r) if merge else r
    banks = {}
    for ride in sorted({s["ride"] for s in splits}):
        recs = [(bank_audio[s["name"]], fine[s["name"]], sal_bank[s["name"]], tuple(s["train"])) for s in splits if fam(s["ride"]) == fam(ride)]
        banks[ride] = stitch.Bank(recs)
        print(f"bank {ride}: {banks[ride].minutes():.1f} min rideable", flush=True)
    metrics = {}
    todo = [s for s in splits if not args.only or args.only in s["name"]]
    fig, ax = plt.subplots(len(todo) + 1, 3, figsize=(18, 3 * (len(todo) + 1)), squeeze=False)
    for i, s in enumerate(todo):
        a, b = (int(t * SR) for t in s["test"]); n = b - a
        wind, clean = data[s["name"]]
        clip = s["name"].split("_", 1)[1]
        dur = sf.info(ROOT / f"data/aligned/{s['name']}_wind.wav").duration
        f0_tr, on, use = tracked(s["name"], wind[a:b], (dur, str(ROOT / f"data/raw/gpmf/{clip}.gpmf")), int(a / SR * 100))
        i0 = int(round((a / SR - stitch.LABEL_T0) * 100))
        f0_true = fine[s["name"]][i0 : i0 + len(f0_tr)]
        t0 = time.time()
        from windclean.physics import evidence
        y_tr, info = stitch.render(banks[s["ride"]], target_f0(f0_tr, args.f0, use), n, steady=1 - evidence(use) if V9 else None)
        gate = gate_curve(on, n)
        from windclean.ambience import off_bed
        y_tr = gate * (y_tr + (ambience(wind[a:b], eq) if amb_on else 0)) + (1 - gate) * off_bed(wind[a:b], eq)
        y_true, info_t = stitch.render(banks[s["ride"]], smooth_f0(f0_true), n)
        tgt = clean[a:b]
        d = out / s["name"]; d.mkdir(exist_ok=True)
        for nm, z in (("0_input", wind[a:b]), ("1_tracked", y_tr), ("2_true_rpm", y_true), ("9_target_clean", tgt)):
            sf.write(d / f"{nm}.wav", norm(z), SR, subtype="PCM_24")
        sf.write(d / "LR_target_vs_tracked.wav", np.stack([norm(tgt), norm(y_tr)], 1), SR, subtype="PCM_24")
        m = dict(render_s=time.time() - t0, runs_tracked={k: v for k, v in info.items() if k in ("runs", "cuts_per_s", "mean_run_s", "load_mismatch", "loop_frac")},
                 runs_true={k: v for k, v in info_t.items() if k in ("runs", "cuts_per_s", "mean_run_s", "load_mismatch", "loop_frac")},
                 tracked=quality.report(y_tr, tgt), true_rpm=quality.report(y_true, tgt), target=quality.report(tgt))
        metrics[s["name"]] = m
        print(f"{s['name']}: cuts/s {info['cuts_per_s']:.2f} (true {info_t['cuts_per_s']:.2f}), "
              f"clicks/s {m['tracked']['clicks_per_s']:.2f} vs target {m['target']['clicks_per_s']:.2f}, "
              f"jitter {m['tracked']['jitter_cents']:.1f} vs {m['target']['jitter_cents']:.1f} c, "
              f"f0 within 100c {m['tracked'].get('f0_within_100c', 0):.0%} (true-rpm {m['true_rpm'].get('f0_within_100c', 0):.0%})", flush=True)
        for j, (z, lab) in enumerate(((wind[a:b], "GoPro"), (tgt, "jacket mic"), (y_tr, "output (tracked)"))):
            f, t, S = signal.stft(z[: 20 * SR], SR, nperseg=8192, noverlap=8192 - 960)
            mm = f <= 1500; L = 20 * np.log10(np.abs(S[mm]) + 1e-9)
            ax[i, j].pcolormesh(t, f[mm], L, vmin=L.max() - 70, vmax=L.max(), shading="auto", cmap="magma")
            ax[i, j].set_title(f"{s['name']}: {lab}", fontsize=9)
    if not args.skip_xpulse:
        from windclean.banks import load_bank
        bank = load_bank("xpulse", float(__import__("os").environ.get("XP_WIND", -31.0)))
        print(f"xpulse bank: {bank.minutes():.1f} min rideable", flush=True)
        gp = load_any(str(ROOT / "data/raw/anini/day_GX010455.m4a")); gp = gp * norm_gain(gp); n = len(gp)
        f0_tr, on, use = tracked("xpulse_GX010455", gp, (n / SR, str(ROOT / "data/raw/gpmf/GX010455.gpmf")))
        from windclean.physics import evidence
        y, info = stitch.render(bank, target_f0(f0_tr, args.f0, use), n, steady=1 - evidence(use) if V9 else None)
        gate = gate_curve(on, n)
        from windclean.ambience import off_bed
        y = gate * (y + (ambience(gp, eq) if amb_on else 0)) + (1 - gate) * off_bed(gp, eq)
        d = out / "xpulse_GX010455"; d.mkdir(exist_ok=True)
        sf.write(d / "1_output.wav", norm(y), SR, subtype="PCM_24")
        sf.write(d / "LR_input_vs_output.wav", np.stack([norm(gp), norm(y)], 1), SR, subtype="PCM_24")
        metrics["xpulse_GX010455"] = dict(runs={k: v for k, v in info.items() if k in ("runs", "cuts_per_s", "mean_run_s", "load_mismatch", "loop_frac")}, output=quality.report(y))
        print(f"xpulse: cuts/s {info['cuts_per_s']:.2f}, mean run {info['mean_run_s']:.1f}s, clicks/s {metrics['xpulse_GX010455']['output']['clicks_per_s']:.2f}, "
              f"jitter {metrics['xpulse_GX010455']['output']['jitter_cents']:.1f} c", flush=True)
        f, t, S = signal.stft(y[: 60 * SR], SR, nperseg=8192, noverlap=8192 - 2400); mm = f <= 1500
        L = 20 * np.log10(np.abs(S[mm]) + 1e-9)
        ax[-1, 0].pcolormesh(t, f[mm], L, vmin=L.max() - 70, vmax=L.max(), shading="auto", cmap="magma"); ax[-1, 0].set_title("xpulse output, first 60 s")
        tt = np.arange(len(f0_tr)) * 0.01
        ax[-1, 1].plot(tt, f0_tr, lw=0.5, label="tracked"); ax[-1, 1].plot(tt, target_f0(f0_tr, args.f0), lw=0.8, label="target"); ax[-1, 1].legend()
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1)
    plt.tight_layout(); plt.savefig(out / "spectrograms.jpg", dpi=55)


if __name__ == "__main__":
    main()
