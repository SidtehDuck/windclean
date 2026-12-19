"""--offroad eval on the Kailasagiri trail pairs, full mixes against the clean phone mic (no ears needed overnight).

usage: offroad_eval.py OUT_DIR     (needs runs/2026-12-19_v10_eval/cache/<clip>.npz from the tracker sweep)
Leave-one-out: the clip under test is out of every bank. Mixes:
  v9_road        bank sunset_v9, v9 prior, ambience -12 dB (what the CLI did before v10)
  v10_road       bank sunset (+Kailasagiri), interim prior, terrain-matched, ambience -12 dB
  offroad        bank sunset_offroad (trail only), near-raw tracker RPM, ambience OFFROAD_GAIN_DB + wind layer
  offroad_big    bank sunset + terrain-matched, near-raw RPM, same mix as offroad
  plus an ambience / wind level sweep on offroad.
Metrics (engine-on frames of the rough parts, r > 0.6):
  rev/s, p90    throttle texture of the re-tracked exhaust (truth: the clean mic's own labels)
  pitch         exhaust pitch within 100 c of the truth
  tone dB       RMS difference of level-normalised 1/3-octave long-term spectra, 50 Hz-8 kHz
  events        mean Pearson r of band log-energy wiggles (20 ms frames minus their 0.5 s mean; 60-250, 250-1k,
                1k-4k, 4k-8k Hz): do bumps, clunks and throttle stabs land when they really did
Writes OUT_DIR/metrics.json and level-matched 30 s clips of the roughest stretch.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from v10_eval import out_rpm, texture  # noqa: E402
from windclean import banks, stitch  # noqa: E402
from windclean.ambience import GAIN_DB, OFFROAD_GAIN_DB, OFFROAD_WIND_DB, ambience, wind_layer  # noqa: E402
from windclean.audio import SR, moving_avg, norm_gain  # noqa: E402
from windclean.gate import gate_curve  # noqa: E402
from windclean.physics import evidence, offroad_target, rpm_prior  # noqa: E402

BANDS = [(60, 250), (250, 1000), (1000, 4000), (4000, 8000)]


def third_oct(x, mask48):
    f, t, S = signal.stft(x, SR, nperseg=8192, noverlap=8192 - 2400)
    P = (np.abs(S) ** 2)[:, np.interp(t * SR, np.arange(len(mask48)), mask48) > 0.5].mean(1)
    fc = 50 * 2 ** (np.arange(0, 22) / 3)
    lt = np.array([10 * np.log10(P[(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))].mean() + 1e-20) for c in fc])
    return lt - lt.mean()


def wiggles(x):
    out = []
    for lo, hi in BANDS:
        y = signal.sosfilt(signal.butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), x)
        e = 10 * np.log10(moving_avg(y.astype(np.float64) ** 2, 960)[::960] + 1e-12)  # 20 ms
        out.append(e - np.convolve(e, np.ones(25) / 25, "same"))
    return np.array(out)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    eq = np.load(ROOT / "models/match_eq.npy")
    b9 = banks.load_bank("sunset_v9")
    trail = ["kailasagiri_GX010351", "kailasagiri_GX010352"]
    metrics = {}
    for nm in trail:
        z = np.load(ROOT / f"runs/2026-12-19_v10_eval/cache/{nm}.npz")
        f0, use, on, rough = z["f0"], z["use"], z["on"], z["rough"]
        banks.SECTIONS["sunset"] = banks.SECTIONS["sunset_v9"] + [k for k in banks.KAILASAGIRI if k != nm]
        banks.SECTIONS["sunset_offroad"] = [k for k in trail if k != nm]
        b10, bo = banks.load_bank("sunset"), banks.load_bank("sunset_offroad")
        gp, _ = sf.read(ROOT / f"data/aligned/{nm}_wind.wav", dtype="float32"); gp = gp * norm_gain(gp); n = len(gp)
        clean, _ = sf.read(ROOT / f"data/aligned/{nm}_clean_eq.wav", dtype="float32")
        clean = clean[:n]  # pairs are sample-aligned (only the f0 labels are centred at +0.256 s)
        lab = np.load(ROOT / f"data/aligned/{nm}_f0.npz")["sal"]; fine = np.load(ROOT / f"data/aligned/{nm}_f0fine.npy")
        truth = np.interp(np.arange(len(f0)) * 0.01, np.arange(len(fine)) * 0.01 + 0.256, np.where(lab > 1, fine * 120, np.nan))
        m = (rough > 0.6) & on
        m48 = np.interp(np.arange(n), np.arange(len(m)) * 480, m.astype(float))
        gate = gate_curve(on, n)
        conf = evidence(use)
        amb12 = ambience(gp, eq, GAIN_DB)
        raw_t = offroad_target(f0, bo.f0_max())
        exh = {
            "v9_road": stitch.render(b9, rpm_prior(f0, conf, f0_max=b9.f0_max()), n, steady=1 - conf)[0][:n],
            "v10_road": stitch.render(b10, rpm_prior(f0, np.maximum(conf, rough), f0_max=b10.f0_max()), n,
                                      steady=(1 - conf) * (1 - rough), terrain=rough)[0][:n],
            "offroad": stitch.render(bo, raw_t, n)[0][:n],
            "offroad_big": stitch.render(b10, raw_t, n, terrain=rough)[0][:n],
        }
        mixes = {}
        for v, y in exh.items():
            y = y * gate
            if v.endswith("road") and not v.startswith("off"):
                mixes[v] = y + gate * amb12
            else:
                mixes[v] = y + gate * (ambience(gp, eq, OFFROAD_GAIN_DB) + wind_layer(gp, np.sqrt(np.mean(y ** 2)), OFFROAD_WIND_DB))
        y = exh["offroad"] * gate
        for a_db in (-12, -9, -6, -3, 0):
            for w_db in (-99, -24, -18, -12):
                mixes[f"sweep_amb{a_db}_wind{w_db}"] = y + gate * (ambience(gp, eq, a_db) + (wind_layer(gp, np.sqrt(np.mean(y ** 2)), w_db) if w_db > -99 else 0))
        lt_true, wg_true = third_oct(clean, m48), wiggles(clean)
        mw = np.interp(np.arange(wg_true.shape[1]) * 960, np.arange(n), m48) > 0.5
        res = dict(truth=texture(np.where(on, truth, np.nan), m))
        for v, mix in mixes.items():
            r = {}
            if not v.startswith("sweep"):
                o = out_rpm(exh[v] * gate)[: len(f0)]; o = np.pad(o, (0, len(f0) - len(o)), constant_values=np.nan)
                ok = ~np.isnan(truth) & ~np.isnan(o) & m
                r["pitch"] = float(np.mean(np.abs(1200 * np.log2(o[ok] / truth[ok])) < 100))
                r["texture"] = texture(np.where(on, o, np.nan), m)
            r["tone_db"] = float(np.sqrt(np.mean((third_oct(mix, m48) - lt_true) ** 2)))
            wg = wiggles(mix)
            r["events"] = float(np.mean([np.corrcoef(wg[b][mw], wg_true[b][mw])[0, 1] for b in range(len(BANDS))]))
            r["events_by_band"] = [round(float(np.corrcoef(wg[b][mw], wg_true[b][mw])[0, 1]), 3) for b in range(len(BANDS))]
            res[v] = r
        metrics[nm] = res
        print(nm, json.dumps({k: v for k, v in res.items() if not k.startswith("sweep")}), flush=True)
        sw = {k: (round(v["tone_db"], 2), round(v["events"], 3)) for k, v in res.items() if k.startswith("sweep")}
        print("  sweep (tone dB, events r):", sw, flush=True)
        # listening: 30 s, roughest confident stretch
        w = 3000
        s0 = int(np.argmax(np.convolve((m & ~np.isnan(truth)).astype(float), np.ones(w), "valid")))
        a, b = s0 * 480, (s0 + w) * 480
        lvl = lambda q: (q * 10 ** (-20 / 20) / (np.sqrt(np.mean(q ** 2)) + 1e-9)).clip(-0.99, 0.99)
        d = out / nm; d.mkdir(exist_ok=True)
        sf.write(d / "0_real_clean_mic.wav", lvl(clean[a:b]), SR, subtype="PCM_24")
        sf.write(d / "1_gopro.wav", lvl(gp[a:b]), SR, subtype="PCM_24")
        for i, v in enumerate(["v9_road", "v10_road", "offroad", "offroad_big"]):
            sf.write(d / f"{i + 2}_{v}.wav", lvl(mixes[v][a:b]), SR, subtype="PCM_24")
        (d / "window.txt").write_text(f"{s0 / 100:.1f}-{(s0 + w) / 100:.1f} s\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
