"""Score systems on the held-out test spans and cut A/B listening clips.

usage: python -m windclean.evaluate OUT_DIR [--ckpt RUN/best.pt [--name model]]

Systems: input (normalised wind), match_eq, dfn3 (pretrained, separate venv),
and optionally a trained checkpoint. Every output is normalised to -20 dBFS
before scoring/listening. Also runs every system on 30 s of two Anini clips
(no reference). Writes OUT_DIR/metrics.md and OUT_DIR/listen/.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .audio import SR, load_any, norm_gain
from .baselines import apply_match_eq, fit_match_eq
from .data import load_pairs, make_splits
from .losses import metrics
from .model import WindClean

ANINI = {"anini_day": ("data/raw/anini/day_GX010455.m4a", 0.4),
         "anini_night": ("data/raw/anini/night_GX010434.m4a", 0.4)}
CLIP_S = 12


def norm(x):
    return (x * norm_gain(x)).astype(np.float32)


def run_model(ckpt, files, out_dir):
    model = WindClean().cuda().eval()
    model.load_state_dict(torch.load(ckpt, map_location="cuda")["model"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        x, _ = sf.read(f, dtype="float32")
        # fp32: with cuDNN's default algorithm choice one fp16 conv returns NaN on the 1660 Ti
        with torch.no_grad():
            y, _ = model(torch.from_numpy(x)[None].cuda())
        sf.write(out_dir / f.name, norm(y[0].float().cpu().numpy()), SR, subtype="FLOAT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--aligned", default="data/aligned")
    ap.add_argument("--ckpt")
    ap.add_argument("--name", default="model")
    args = ap.parse_args()
    out = Path(args.out_dir)
    inp, tgt = out / "input", out / "target"
    inp.mkdir(parents=True, exist_ok=True); tgt.mkdir(exist_ok=True)

    splits = make_splits(args.aligned)
    data = load_pairs(args.aligned, splits)
    # inputs: full test span per clip + 30 s Anini excerpts
    for s in splits:
        a, b = (int(t * SR) for t in s["test"])
        w, c = data[s["name"]]
        sf.write(inp / f"{s['name']}.wav", w[a:b], SR, subtype="FLOAT")
        sf.write(tgt / f"{s['name']}.wav", c[a:b], SR, subtype="FLOAT")
    for name, (path, frac) in ANINI.items():
        if not (inp / f"{name}.wav").exists():
            x = load_any(path)
            s = int(len(x) * frac)
            sf.write(inp / f"{name}.wav", norm(x[s : s + 30 * SR]), SR, subtype="FLOAT")
    files = sorted(inp.glob("*.wav"))

    systems = ["input", "match_eq", "dfn3"]
    if not (out / "match_eq").exists():
        g = fit_match_eq(data, splits)
        np.save(out / "match_eq_gain_db.npy", g)
        (out / "match_eq").mkdir()
        for f in files:
            x, _ = sf.read(f, dtype="float32")
            sf.write(out / "match_eq" / f.name, norm(apply_match_eq(x, g)), SR, subtype="FLOAT")
    if not (out / "dfn3").exists():
        subprocess.run([".venv-dfn/bin/python", "-I", "tools/dfn_enhance.py", str(out / "dfn3"),
                        *map(str, files)], check=True)
        for f in (out / "dfn3").glob("*.wav"):
            x, _ = sf.read(f, dtype="float32")
            sf.write(f, norm(x), SR, subtype="FLOAT")
    if args.ckpt:
        run_model(args.ckpt, files, out / args.name)
    systems += sorted(p.name for p in out.iterdir()
                      if p.is_dir() and p.name not in {"input", "target", "listen", *systems})

    # metrics on test spans
    rows = {}
    for sysname in systems:
        per = []
        for s in splits:
            y, _ = sf.read((inp if sysname == "input" else out / sysname) / f"{s['name']}.wav", dtype="float32")
            t, _ = sf.read(tgt / f"{s['name']}.wav", dtype="float32")
            n = min(len(y), len(t))
            per.append(metrics(torch.from_numpy(y[:n])[None], torch.from_numpy(t[:n])[None]))
        rows[sysname] = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    (out / "metrics.json").write_text(json.dumps(rows, indent=1))
    keys = list(next(iter(rows.values())))
    md = ["| system | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    md += [f"| {k} | " + " | ".join(f"{v[c]:.2f}" for c in keys) + " |" for k, v in rows.items()]
    (out / "metrics.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # listening clips: 12 s from the middle of each test span; Anini full 30 s
    for f in files:
        d = out / "listen" / f.stem
        d.mkdir(parents=True, exist_ok=True)
        x, _ = sf.read(f, dtype="float32")
        a = 0 if f.stem.startswith("anini") else max(0, len(x) // 2 - CLIP_S * SR // 2)
        b = len(x) if f.stem.startswith("anini") else a + CLIP_S * SR
        srcs = [("0_input", inp)] + [(f"{i + 1}_{n}", out / n) for i, n in enumerate(systems[1:])]
        if not f.stem.startswith("anini"):
            srcs.append(("9_target_clean", tgt))
        for label, folder in srcs:
            y, _ = sf.read(folder / f.name, dtype="float32")
            sf.write(d / f"{label}.wav", 0.5 * y[a:b] / max(np.abs(y[a:b]).max(), 1e-6) * 1.0, SR, subtype="PCM_24")


if __name__ == "__main__":
    main()
