"""Exhaust banks for the CLI: which clean recordings the output is stitched from.

Anyone: build a bank from your own clean recordings of your bike (a mic out of the wind: inside a jacket,
under a deadcat, on the exhaust), riding normally, a few minutes or more:
    windclean --build-bank mybike clean1.wav clean2.m4a ...      -> models/banks/mybike/
then  windclean ride.MP4 -o out/ --bank mybike
Labels (engine pitch per 10 ms, pitch confidence, windiness) are computed once and saved next to the audio.

Shipped banks (models/banks/, exported with tools/export_bank.py): scrambler400x (= sunset), scrambler400x_offroad
(= sunset_offroad), himalayan450, aprilia_rs457 (= aprilia), xpulse210.
Built-in banks on Sid's machine (source data not distributed):
sunset  = Triumph Scrambler 400 X (v10; shipped as scrambler400x): jacket mic highway ride (3 clips) + the clean sections of two 2026
          phone rides and the 2025 Kailasagiri ride (highway + trail), tone-matched to the jacket mic (tools/prep_ride.py).
          Every frame carries its ride's terrain (GoPro accelerometer), so trail riding stitches from trail sources.
sunset_v9 = v9's bank (no Kailasagiri); sunset_v6 = the jacket mic clips only (v6)
himalayan = Royal Enfield Himalayan 450, phone ride, clean sections tone-matched (source slightly muffled)
aprilia = RS457 twin, 1 clip (usable part)
xpulse  = XPulse 200 jacket memos from Anini (windy; only stretches with a clear engine are used)
xpulse210 = XPulse 210, Kailasagiri broken-tarmac clip, clean sections tone-matched
sunset_offroad = Scrambler on trail only (Kailasagiri 351/352), looser sections (engine partly masked by impacts and
          low revs off-road): the --offroad bank
For the CLI every usable second is used (the eval keeps test spans out; the CLI doesn't need to).
"""
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from . import pitch, stitch
from .windness import windness
from .audio import SR, load_any, norm_gain
from .data import USABLE_END

ROOT = Path(__file__).resolve().parents[1]
CLIPS = {"sunset": ["GX010242", "GX010243", "GX020243"], "aprilia": ["GX010365"]}
CLIPS["sunset_v6"] = CLIPS["sunset_v9"] = CLIPS["sunset"]
KAILASAGIRI = ["kailasagiri_GX010348", "kailasagiri_GX010351", "kailasagiri_GX010352", "kailasagiri_GX010353"]
SECTIONS = {"sunset_v9": ["scr18_GX010994", "scr18_GX010996"], "himalayan": ["himmy_Himmy450"],
            "xpulse210": ["kailasagiri_GX010349"]}  # EQ'd usable sections
SECTIONS["sunset"] = SECTIONS["sunset_v9"] + KAILASAGIRI
SECTIONS["sunset_offroad"] = ["kailasagiri_GX010351", "kailasagiri_GX010352"]
SEG_FILE = {"sunset_offroad": "segments_offroad"}  # default: segments (tools/prep_ride.py)
# trail engine pitch is patchier (impacts, low revs): at the default 1.0 the trail bank fell apart into ~0.6 s pieces
# (1.16 cuts/s on 351); 0.6 = the section threshold: 0.55 cuts/s, 2.5 -> 6.8 min rideable (352 only)
SAL_MIN = {"sunset_offroad": 0.6}
MEMOS = {"xpulse": ["data/raw/anini/Voice 251014_082225.m4a", "data/raw/anini/Voice 251014_085343.m4a"]}
NAMES = sorted(CLIPS) + sorted(MEMOS) + ["himalayan"]
MEMO_WIND_MAX = -31.0  # dB (windness): the clean jacket mic's 90th percentile; windier memo stretches are not used


BANKS = ROOT / "models/banks"


def build_bank(name, paths, log=print):
    """Label clean recordings (engine f0, salience, windiness) and store them as a named bank."""
    import json
    d = BANKS / name
    new = not d.exists()
    d.mkdir(parents=True, exist_ok=True)
    items = []
    for i, src in enumerate(map(Path, paths)):
        x = load_any(src); x = (x * norm_gain(x)).astype(np.float32)
        f0c, sal, _ = pitch.track(x)
        f0 = pitch.refine(x, f0c, np.arange(len(f0c)) * 0.01 + 0.256)
        f0, flipped = pitch.octave_fix(x, f0)  # windy recordings get half-pitch labels; a twin's half-order would too (rare)
        w = windness(x, len(sal))
        sf.write(d / f"{i:02d}.flac", x * 0.5, SR, subtype="PCM_24")  # -6 dB headroom; level is re-normalised on load
        np.savez(d / f"{i:02d}.npz", f0=f0, sal=sal, wind=w)
        items.append(dict(file=f"{i:02d}.flac", source=src.name, seconds=round(len(x) / SR, 1)))
        log(f"  {src.name}: {len(x) / SR:.0f}s, confident pitch {np.mean(sal > 1.0):.0%}, calm {np.mean(w < MEMO_WIND_MAX):.0%}, octave-fixed {flipped:.0%}")
    (d / "bank.json").write_text(json.dumps(dict(name=name, recordings=items), indent=1))
    b = load_bank(name)
    log(f"bank {name}: {b.minutes():.1f} min rideable -> {d}")
    if b.minutes() < 0.05:
        if new:
            shutil.rmtree(d)
        raise SystemExit("No usable engine sound in these recordings (too windy, too quiet, or no engine), so this bank cannot be used.")
    if b.minutes() < 2:
        log("  That is little: expect audible repeats. 2 minutes or more of calm, varied riding work better.")
    return d


def _base(n):
    return "sunset" if n.startswith("sunset") else n  # sunset_offroad has no CLIPS entry, so this never reaches it


def _aligned(n, clip):
    return ROOT / f"data/aligned/{_base(n)}_{clip}_clean.wav"


def _terrain(nm, n):
    """0 tarmac .. 1 off-road per label frame, from the pair's GoPro telemetry (zeros if there is none)."""
    from .gate import roughness
    g = ROOT / f"data/raw/gpmf/{nm.split('_', 1)[1]}.gpmf"
    return roughness(str(g), n / 100, n) if g.exists() else np.zeros(n)


def _sections(name):
    """Tone-matched usable sections of phone rides: (audio, f0, salience zeroed outside the sections, span)."""
    import json
    recs = []
    for nm in SECTIONS.get(name, []):
        x, _ = sf.read(ROOT / f"data/aligned/{nm}_clean_eq.wav", dtype="float32"); x = x * norm_gain(x)
        sal = np.load(ROOT / f"data/aligned/{nm}_f0.npz")["sal"]
        keep = np.zeros(len(sal), bool)
        for a, b in json.loads((ROOT / f"data/aligned/{nm}_{SEG_FILE.get(name, 'segments')}.json").read_text()):
            keep[int(a * 100) : int(b * 100)] = True
        recs.append((x, np.load(ROOT / f"data/aligned/{nm}_f0fine.npy"), np.where(keep, sal, 0.0), (0.0, len(x) / SR),
                     _terrain(nm, len(sal))))
    return recs


def bank_names():
    builtin = {n for n in CLIPS if _aligned(n, CLIPS[n][0]).exists()}
    builtin |= {n for n in SECTIONS if (ROOT / f"data/aligned/{SECTIONS[n][0]}_segments.json").exists()}
    builtin |= {n for n, m in MEMOS.items() if (ROOT / m[0]).exists()}
    return sorted(builtin | {p.parent.name for p in BANKS.glob("*/bank.json")})


def _memo_labels(path):
    cache = ROOT / "models/banks" / (Path(path).stem.replace(" ", "_") + "_f0.npz")
    x = load_any(ROOT / path); x = x * norm_gain(x)
    if cache.exists():
        z = np.load(cache); return x, pitch.octave_fix(x, z["f0"])[0], z["sal"]
    f0c, sal, _ = pitch.track(x)
    f0 = pitch.refine(x, f0c, np.arange(len(f0c)) * 0.01 + 0.256)
    f0 = pitch.octave_fix(x, f0)[0]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, f0=f0, sal=sal)
    return x, f0, sal


def load_bank(name, wind_max=MEMO_WIND_MAX):
    recs, sal_min = load_recordings(name, wind_max)
    return stitch.Bank(recs, sal_min=sal_min)


def load_recordings(name, wind_max=MEMO_WIND_MAX):
    """The bank's recordings as (audio, f0, salience, (t_start, t_end)[, terrain]) plus its salience threshold."""
    recs = []
    built = BANKS / name / "bank.json"
    if built.exists():
        import json
        meta = json.loads(built.read_text())
        for it in meta["recordings"]:
            x, _ = sf.read(BANKS / name / it["file"], dtype="float32")
            z = np.load(BANKS / name / it["file"].replace(".flac", ".npz"))
            if meta.get("format", 1) >= 2:  # exported stretches: level, masking and terrain already baked in
                a, b = z["span"]
                recs.append((x * meta["gain"], z["f0"], z["sal"], (float(a), float(b)), z["terrain"]))
            else:  # --build-bank: whole recordings, windy stretches masked here
                x = x * norm_gain(x)
                recs.append((x, z["f0"], np.where(z["wind"] < wind_max, z["sal"], 0.0), (0.0, len(x) / SR)))
        return recs, meta.get("sal_min", 1.0)
    if name in CLIPS and not _aligned(name, CLIPS[name][0]).exists():
        raise SystemExit(f"bank {name!r} is built from recordings that aren't distributed; "
                         f"build your own with: windclean --build-bank NAME clean_recording...")
    if name in CLIPS:
        for clip in CLIPS[name]:
            nm = f"{_base(name)}_{clip}"
            x, _ = sf.read(ROOT / f"data/aligned/{nm}_clean.wav", dtype="float32")
            end = USABLE_END.get(nm, len(x) / SR)
            x = x * norm_gain(x[: int(end * SR)])
            sal = np.load(ROOT / f"data/aligned/{nm}_f0.npz")["sal"]
            recs.append((x, np.load(ROOT / f"data/aligned/{nm}_f0fine.npy"), sal, (0.0, end), _terrain(nm, len(sal))))
        return recs + (_sections(name) if name != "sunset_v6" else []), 1.0
    if name in SECTIONS:
        return _sections(name), SAL_MIN.get(name, 1.0)
    if name in MEMOS:
        for memo in MEMOS[name]:
            x, f0, sal = _memo_labels(memo)
            calm = windness(x, len(sal)) < wind_max
            recs.append((x, f0, np.where(calm, sal, 0.0), (0.0, len(x) / SR)))
        return recs, 1.0
    raise SystemExit(f"unknown bank {name!r}; choose from {', '.join(bank_names())} or build one with --build-bank")
