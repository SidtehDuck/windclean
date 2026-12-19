"""v10 off-road eval on the Kailasagiri pairs: GoPro wind audio in, compare against the clean phone mic.

usage: v10_eval.py OUT_DIR CLIP [CLIP ...]     (CLIP = kailasagiri_GX0103xx)
Leave-one-out: the clip under test is dropped from the v10 bank. Variants (exhaust only, no ambience):
  v9      prior conf = evidence, steady = 1 - evidence, bank sunset_v9
  interim prior conf = max(evidence, rough), steady = (1-ev)(1-rough), bank sunset_v9 (the Spiti fix)
  v10     interim + terrain-matched sources, bank sunset (with Kailasagiri, minus this clip)
  v10_hybrid (listening only) v10 with the de-winded GoPro layer raised by up to HYBRID_DB off-road (Sid: off-road is
          slow and less windy, so keep more of the real GoPro there)
Throttle texture = reversals/s (sign changes of slopes > 300 rpm/s, 0.25 s smoothed) and p90 |rpm/s|, on
rough (r > 0.6) and tarmac (r < 0.3) frames; truth = the clean mic's own labels. Output texture is measured by
re-tracking the rendered audio. Writes OUT_DIR/metrics.json and level-matched 30 s listening clips.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windclean import banks, pitch, stitch  # noqa: E402
from windclean.ambience import GAIN_DB, ambience  # noqa: E402
from windclean.audio import SR, norm_gain  # noqa: E402
from windclean.gate import engine_state, imu_motion_db, roughness  # noqa: E402
from windclean.physics import evidence, rpm_prior  # noqa: E402
from windclean.tracker import Tracker, track_file  # noqa: E402


HYBRID_DB = 9.0  # ambience -12 dB -> -3 dB at full roughness (the engine-off bed sits at +3)


def texture(rpm, mask):
    """(seconds, reversals/s, p90 |rpm/s|) over mask frames; rpm NaN where unknown."""
    good = ~np.isnan(rpm)
    if good.sum() < 100:
        return 0.0, float("nan"), float("nan")
    x = np.interp(np.arange(len(rpm)), np.flatnonzero(good), rpm[good])
    d = np.gradient(signal.savgol_filter(x, 25, 2)) * 100
    ok = good & mask
    big = np.abs(d) > 300
    sg = np.sign(d)
    rev, last = 0, 0
    for i in np.flatnonzero(ok & big):
        if last and sg[i] != last:
            rev += 1
        last = sg[i]
    s = ok.sum() / 100
    return s, rev / max(s, 1), float(np.percentile(np.abs(d[ok]), 90)) if ok.any() else float("nan")


def out_rpm(y):
    f0c, sal, _ = pitch.track(y)
    f0 = pitch.refine(y, f0c, np.arange(len(f0c)) * 0.01 + 0.256)
    return np.where(sal > 1.0, f0 * 120, np.nan)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tracker = Tracker().to(dev).eval()
    tracker.load_state_dict(torch.load(ROOT / "models/tracker.pt", map_location=dev, weights_only=True))
    b9 = banks.load_bank("sunset_v9")
    metrics = {}
    for nm in sys.argv[2:]:
        clip = nm.split("_", 1)[1]
        banks.SECTIONS["sunset"] = banks.SECTIONS["sunset_v9"] + [k for k in banks.KAILASAGIRI if k != nm]
        b10 = banks.load_bank("sunset")
        gp, _ = sf.read(ROOT / f"data/aligned/{nm}_wind.wav", dtype="float32"); gp = gp * norm_gain(gp); n = len(gp)
        with torch.no_grad():
            f0, use, _ = track_file(tracker, gp, dev)
        g = str(ROOT / f"data/raw/gpmf/{clip}.gpmf")
        rough = roughness(g, n / SR, len(f0))
        on, f0, _ = engine_state(gp, imu_motion_db(g, n / SR, len(f0)), f0)
        conf = evidence(use)
        # truth on the GoPro frame grid (clean labels are centred at j*10 ms + 0.256 s)
        lab = np.load(ROOT / f"data/aligned/{nm}_f0.npz")["sal"]; fine = np.load(ROOT / f"data/aligned/{nm}_f0fine.npy")
        tl = np.arange(len(fine)) * 0.01 + 0.256; tg = np.arange(len(f0)) * 0.01
        truth = np.interp(tg, tl, np.where(lab > 1.0, fine * 120, np.nan))
        ok_t = ~np.isnan(truth) & on
        rough_m, tar_m = rough > 0.6, rough < 0.3
        acc = lambda est, m: float(np.mean(np.abs(1200 * np.log2(est[ok_t & m] * 120 / truth[ok_t & m])) < 100)) if (ok_t & m).any() else float("nan")
        res = dict(rough_frac=float(rough_m.mean()), tracker_acc_rough=acc(f0, rough_m), tracker_acc_tarmac=acc(f0, tar_m),
                   truth=dict(rough=texture(truth, rough_m & on), tarmac=texture(truth, tar_m & on)))
        variants = {
            "v9": (b9, rpm_prior(f0, conf, f0_max=b9.f0_max()), 1 - conf, None),
            "interim": (b9, rpm_prior(f0, np.maximum(conf, rough), f0_max=b9.f0_max()), (1 - conf) * (1 - rough), None),
            "v10": (b10, rpm_prior(f0, np.maximum(conf, rough), f0_max=b10.f0_max()), (1 - conf) * (1 - rough), rough),
        }
        ys = {}
        for v, (bank, tgt, steady, terr) in variants.items():
            y, info = stitch.render(bank, tgt, n, steady=steady, terrain=terr)
            y = y[:n] * on_gate(on, n)
            ys[v] = y
            o = out_rpm(y)[: len(f0)]; o = np.pad(o, (0, len(f0) - len(o)), constant_values=np.nan)
            res[v] = dict(target_acc_rough=acc(tgt, rough_m),
                          target_acc_tarmac=acc(tgt, tar_m),
                          target=dict(rough=texture(np.where(on, tgt * 120, np.nan), rough_m), tarmac=texture(np.where(on, tgt * 120, np.nan), tar_m)),
                          output=dict(rough=texture(np.where(on, o, np.nan), rough_m), tarmac=texture(np.where(on, o, np.nan), tar_m)),
                          cuts_per_s=info["cuts_per_s"])
            print(f"{nm} {v}: done", flush=True)
        metrics[nm] = res
        print(json.dumps({nm: res}, indent=1), flush=True)
        # listening: 30 s around the roughest confident stretch
        w = 3000
        sc = np.convolve((rough_m & ok_t).astype(float), np.ones(w), "valid")
        s0 = int(np.argmax(sc))
        a, b = s0 * 480, (s0 + w) * 480
        clean, _ = sf.read(ROOT / f"data/aligned/{nm}_clean_eq.wav", dtype="float32")
        lvl = lambda z: (z * 10 ** (-20 / 20) / (np.sqrt(np.mean(z ** 2)) + 1e-9)).clip(-0.99, 0.99)
        eq = np.load(ROOT / "models/match_eq.npy")
        amb = ambience(gp, eq, GAIN_DB)
        r48 = np.interp(np.arange(n), np.arange(len(rough)) * 480, rough).astype(np.float32)
        gate = on_gate(on, n)
        mixes = {v: y + gate * amb for v, y in ys.items()}  # the CLI mix (engine-off bed aside)
        mixes["v10_hybrid"] = ys["v10"] + gate * amb * 10 ** (HYBRID_DB * r48 / 20)
        d = out / nm; d.mkdir(exist_ok=True)
        sf.write(d / "0_real_clean_mic.wav", lvl(clean[a:b]), SR, subtype="PCM_24")
        sf.write(d / "1_gopro.wav", lvl(gp[a:b]), SR, subtype="PCM_24")
        for i, (v, y) in enumerate(mixes.items()):
            sf.write(d / f"{i + 2}_{v}.wav", lvl(y[a:b]), SR, subtype="PCM_24")
        (d / "window.txt").write_text(f"{s0 / 100:.1f}-{(s0 + w) / 100:.1f} s of {nm}\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))


def on_gate(on, n):
    from windclean.gate import gate_curve
    return gate_curve(on, n)


if __name__ == "__main__":
    main()
