"""Export a built-in bank as a portable bank folder (models/banks/NAME/) that anyone can download and use.

usage: export_bank.py SOURCE_BANK NAME [--note TEXT]
Keeps only the rideable stretches of each recording (+1.5 s of context each side, so the rideable mask comes out the
same), at the level the bank sees them (no per-stretch renormalisation), with engine pitch, salience (already
masked to the clean sections) and terrain per 10 ms frame.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windclean import banks, stitch  # noqa: E402
from windclean.audio import SR  # noqa: E402

PAD_S = 1.5
MERGE_S = 2.0


def spans(ride):
    """(first, last+1) frame index of each rideable stretch, merging gaps under MERGE_S."""
    idx = np.flatnonzero(ride)
    if not len(idx):
        return []
    cuts = np.flatnonzero(np.diff(idx) > MERGE_S * 100)
    return list(zip(idx[np.r_[0, cuts + 1]], idx[np.r_[cuts, len(idx) - 1]] + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source"); ap.add_argument("name"); ap.add_argument("--note", default="")
    a = ap.parse_args()
    recs, sal_min = banks.load_recordings(a.source)
    bank = stitch.Bank(recs, sal_min=sal_min)
    d = banks.BANKS / a.name
    d.mkdir(parents=True, exist_ok=True)
    items, k = [], 0
    for r, (x, f0, sal, (t0, t1), *terr) in enumerate(recs):
        ride = bank.ride[bank.rec == r]
        n = len(ride)
        terr = np.asarray(terr[0], float)[:n] if terr else np.zeros(n)
        for j0, j1 in spans(ride):
            j0 = max(0, j0 - int(PAD_S * 100)); j1 = min(n, j1 + int(PAD_S * 100))
            s0, s1 = j0 * SR // 100, min(len(x), (j1 * SR) // 100 + int(stitch.LABEL_T0 * SR) + SR // 10)
            y = np.asarray(x[s0:s1], np.float32)
            peak = float(np.abs(y).max())
            sf.write(d / f"{k:03d}.flac", y * 0.5, SR, subtype="PCM_16")  # x0.5 headroom, undone on load; 16 bit is ~70 dB under the mic noise
            # the source's usable span (t0, t1) in this stretch's time; labels stay frame-aligned (frame j0 -> 0)
            span = (max(0.0, t0 - j0 / 100), min(len(y) / SR, t1 - j0 / 100))
            np.savez_compressed(d / f"{k:03d}.npz", f0=f0[j0:j1].astype(np.float32), sal=sal[j0:j1].astype(np.float32),
                                terrain=terr[j0:j1].astype(np.float32), span=np.array(span))
            items.append(dict(file=f"{k:03d}.flac", seconds=round(len(y) / SR, 1), peak=round(peak, 3),
                              terrain=round(float(terr[j0:j1].mean()), 2)))
            k += 1
    (d / "bank.json").write_text(json.dumps(dict(name=a.name, note=a.note, format=2, sal_min=sal_min, gain=2.0,
                                                 recordings=items), indent=1))
    b = banks.load_bank(a.name)
    mb = sum(p.stat().st_size for p in d.iterdir()) / 1e6
    print(f"{a.source}: {bank.minutes():.1f} min rideable -> {a.name}: {b.minutes():.1f} min, {k} stretches, "
          f"{sum(i['seconds'] for i in items) / 60:.1f} min audio, {mb:.0f} MB, max peak {max(i['peak'] for i in items):.2f}")


if __name__ == "__main__":
    main()
