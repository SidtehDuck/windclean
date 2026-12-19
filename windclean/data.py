"""Splits, training dataset and augmentation.

Splits are contiguous per clip: first 80 % train, next 10 % val, last 10 %
test, 2 s guard gaps. Each pair is level-normalised as a whole file (input and
target separately) to REF_DBFS, matching what the CLI does at inference.
"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal

from .audio import SR, norm_gain

# usable end per pair (s); aprilia 495 s+ = bike stopped + chatter (Sid: exclude)
USABLE_END = {"aprilia_GX010365": 495.0}
GUARD = 2.0


def make_splits(aligned_dir):
    pairs = json.loads((Path(aligned_dir) / "pairs.json").read_text())
    out = []
    for p in pairs:
        L = min(p["dur_s"], USABLE_END.get(p["name"], p["dur_s"]))
        a, b = 0.8 * L, 0.9 * L
        out.append({"name": p["name"], "ride": p["ride"], "usable_s": L,
                    "train": [0.0, a - GUARD / 2], "val": [a + GUARD / 2, b - GUARD / 2],
                    "test": [b + GUARD / 2, L]})
    return out


def load_pairs(aligned_dir, splits):
    """name -> (wind, clean), both normalised over the usable span."""
    data = {}
    for s in splits:
        n = int(s["usable_s"] * SR)
        w, _ = sf.read(Path(aligned_dir) / f"{s['name']}_wind.wav", dtype="float32")
        c, _ = sf.read(Path(aligned_dir) / f"{s['name']}_clean.wav", dtype="float32")
        w, c = w[:n], c[:n]
        data[s["name"]] = (w * norm_gain(w), c * norm_gain(c))
    return data


# ---------------------------------------------------------------- augmentation

def _gust_envelope(n, rng):
    # slow random walk in dB, 2-20 Hz control rate, exponentiated
    k = max(n // SR * 8, 4)
    walk = np.cumsum(rng.normal(0, 2.0, k))
    walk -= walk.mean()
    env = np.interp(np.linspace(0, k - 1, n), np.arange(k), walk)
    return 10 ** (np.clip(env, -20, 12) / 20)


def synth_wind(n, rng):
    lo = rng.normal(0, 1, n)
    sos = signal.butter(2, rng.uniform(60, 400), "lowpass", fs=SR, output="sos")
    rumble = signal.sosfilt(sos, lo)
    hiss = signal.sosfilt(signal.butter(1, 2000, "highpass", fs=SR, output="sos"), rng.normal(0, 1, n))
    x = rumble / (rumble.std() + 1e-9) + rng.uniform(0, 0.3) * hiss / (hiss.std() + 1e-9)
    return (x * _gust_envelope(n, rng)).astype(np.float32)


def random_eq(x, rng):
    sos = []
    for kind in ("low", "high"):
        g = rng.uniform(-6, 6)
        f = rng.uniform(80, 300) if kind == "low" else rng.uniform(2000, 8000)
        sos.append(_shelf(kind, f, g))
    for _ in range(rng.integers(0, 3)):
        sos.append(_peak(rng.uniform(150, 6000), rng.uniform(-6, 6), rng.uniform(0.5, 2.0)))
    return signal.sosfilt(np.vstack(sos), x).astype(np.float32)


def _shelf(kind, f0, gain_db):
    # RBJ cookbook shelves, S = 1
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f0 / SR
    cs, sn = np.cos(w), np.sin(w); al = sn / 2 * np.sqrt(2)
    s = 1 if kind == "low" else -1
    b0 = A * ((A + 1) - s * (A - 1) * cs + 2 * np.sqrt(A) * al)
    b1 = s * 2 * A * ((A - 1) - s * (A + 1) * cs)
    b2 = A * ((A + 1) - s * (A - 1) * cs - 2 * np.sqrt(A) * al)
    a0 = (A + 1) + s * (A - 1) * cs + 2 * np.sqrt(A) * al
    a1 = -s * 2 * ((A - 1) + s * (A + 1) * cs)
    a2 = (A + 1) + s * (A - 1) * cs - 2 * np.sqrt(A) * al
    return np.array([b0, b1, b2, a0, a1, a2]) / a0


def _peak(f0, gain_db, q):
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f0 / SR; al = np.sin(w) / (2 * q)
    b = [1 + al * A, -2 * np.cos(w), 1 - al * A]
    a = [1 + al / A, -2 * np.cos(w), 1 - al / A]
    return np.array(b + a) / a[0]


class PairCrops(torch.utils.data.Dataset):
    """Random augmented crops from the train spans. Length = steps per epoch."""

    def __init__(self, data, splits, crop_s=4.0, n_items=4000, augment=True, upweight=None):
        self.data, self.crop, self.n, self.augment = data, int(crop_s * SR), n_items, augment
        self.spans, w = [], []
        for s in splits:
            a, b = s["train"]
            self.spans.append((s["name"], int(a * SR), int(b * SR)))
            w.append((b - a) * (upweight or {}).get(s["ride"], 1.0))
        self.p = np.array(w) / np.sum(w)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng()
        name, a, b = self.spans[rng.choice(len(self.spans), p=self.p)]
        wind, clean = self.data[name]
        # joint speed/pitch change (other RPM ranges / bikes): read k/40 x crop, resample to crop
        k = rng.integers(34, 47) if self.augment else 40
        need = self.crop * k // 40 + 64
        s = rng.integers(a, b - need)
        x, y = wind[s : s + need], clean[s : s + need]
        if k != 40:
            x, y = signal.resample_poly(x, 40, k), signal.resample_poly(y, 40, k)
        x, y = x[: self.crop].astype(np.float32), y[: self.crop].astype(np.float32)
        if self.augment:
            if rng.random() < 0.7:
                x = random_eq(x, rng)
            if rng.random() < 0.5:
                wn = synth_wind(len(x), rng)
                snr = rng.uniform(-5, 15)
                x = x + wn * x.std() / (wn.std() + 1e-9) * 10 ** (-snr / 20)
                x = x * 10 ** (-20 / 20) / (x.std() + 1e-9)  # re-normalise to ref level
            if rng.random() < 0.15:
                drive = rng.uniform(1.5, 4)
                x = np.tanh(drive * x) / drive * (1 + 0.0 * x)
            x = x * 10 ** (rng.uniform(-6, 6) / 20)
            sh = rng.integers(-144, 145)  # +-3 ms
            x = np.roll(x, sh)
        return torch.from_numpy(np.ascontiguousarray(x, np.float32)), torch.from_numpy(y)


def fixed_chunks(data, splits, which, chunk_s=8.0):
    """Deterministic non-overlapping chunks of a split (for val/test)."""
    n = int(chunk_s * SR)
    out = []
    for s in splits:
        a, b = (int(t * SR) for t in s[which])
        w, c = data[s["name"]]
        for i in range(a, b - n + 1, n):
            out.append((s["name"], i / SR, w[i : i + n], c[i : i + n]))
    return out
