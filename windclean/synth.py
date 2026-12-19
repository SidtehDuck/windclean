"""Exhaust synthesiser (DDSP-style): tracked RPM + GoPro cues -> exhaust audio.

Conditioning per 10 ms frame: log f0, f0 slope (throttle cue), GoPro log energy
in 8 bands (load / throttle / ambience cue, level-normalised), bike id.
A BiGRU (offline, sees both directions) predicts per frame:
  - amplitudes of K harmonics of f0 (softmax distribution x overall level),
  - a phase offset per harmonic (cos/sin) -> the per-cycle pulse shape, which
    carries the firing pattern (the 270-degree twin's lope, the single's thump),
  - a 64-band filter for shaped noise (rasp / roar / air).
Audio: y = sum_k a_k sin(k*phi + theta_k) + filtered noise, phi = integral of f0.
Per-cycle jitter: small random f0 wobble + per-harmonic amplitude flutter.
Loss: multi-resolution STFT against the clean jacket mic, magnitude only.
Short STFT windows (<= one engine cycle) see the pulse shape, so phases are learned.

usage: python -m windclean.synth RUN_DIR [--steps 6000]
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal

from .audio import SR
from .data import load_pairs, make_splits
from .losses import mrstft

FRAME = 480  # 10 ms
K = 64  # harmonics
N_NOISE = 64
LABEL_T0 = 0.256  # clean f0 label frame i is centred at i*10 ms + 0.256 s
BIKES = {"sunset": 0, "aprilia": 1, "anini": 2}
GP_BANDS = np.array([20, 80, 160, 320, 640, 1280, 2560, 5120, 12000])


def f0_at(f0_track, times):
    """Clean-label f0 (Hz) at arbitrary times (s)."""
    return np.interp(times, np.arange(len(f0_track)) * 0.01 + LABEL_T0, f0_track).astype(np.float32)


def gopro_bands(x):
    """Log energy per 10 ms frame in 8 bands (frames, 8), centred frames."""
    f, _, S = signal.stft(x, SR, nperseg=2048, noverlap=2048 - FRAME, boundary="even", padded=True)
    P = np.abs(S) ** 2
    out = np.stack([P[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(GP_BANDS[:-1], GP_BANDS[1:])], 1)
    return np.log(out + 1e-8).astype(np.float32)


def cond_features(f0, gp, bike):
    """(frames, C): log f0, slope, 8 GoPro bands, bike one-hot."""
    lf = np.log2(np.maximum(f0, 10.0))
    slope = np.gradient(lf) * 100  # octaves / s
    gpn = gp - np.median(gp, 0, keepdims=True)
    onehot = np.zeros((len(f0), len(BIKES)), np.float32); onehot[:, bike] = 1
    return np.concatenate([(lf - 5.3)[:, None], np.clip(slope, -4, 4)[:, None] / 2, gpn / 4, onehot], 1).astype(np.float32)


class ExhaustSynth(nn.Module):
    def __init__(self, c_in=10 + len(BIKES), hidden=256):
        super().__init__()
        self.pre = nn.Sequential(nn.Linear(c_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.rnn = nn.GRU(hidden, hidden, 2, batch_first=True, bidirectional=True)
        self.post = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU())
        self.amp = nn.Linear(hidden, K + 1)  # distribution + overall level
        self.phase = nn.Linear(hidden, 2 * K)
        self.noise = nn.Linear(hidden, N_NOISE)
        with torch.no_grad():  # start audible with a natural 1/k roll-off, so harmonics get gradient
            self.amp.bias[0] = 2.0
            self.amp.bias[1:] = -1.5 * torch.log(torch.arange(1, K + 1).float())
        self.noise_gain = 1.0  # ramped from 0 during early training

    def controls(self, cond):
        h, _ = self.rnn(self.pre(cond))
        h = self.post(h)
        a = self.amp(h)
        level = 2 * torch.sigmoid(a[..., :1] - 2) ** 2  # overall harmonic level
        dist = torch.softmax(a[..., 1:], -1)
        pc = self.phase(h).view(*h.shape[:2], K, 2)
        theta = torch.atan2(pc[..., 1], pc[..., 0])
        noise = 2 * torch.sigmoid(self.noise(h) - 3) ** 2
        return level * dist, theta, noise

    def forward(self, cond, f0, jitter=0.0):
        """cond (B,T,C), f0 (B,T) Hz per frame -> audio (B, T*FRAME)."""
        amps, theta, noise_mag = self.controls(cond)
        B, T = f0.shape
        n = T * FRAME
        up = lambda z: F.interpolate(z.transpose(1, 2), size=n, mode="linear", align_corners=False).transpose(1, 2)
        f0s = up(f0[..., None])[..., 0]
        if jitter > 0:  # slow random wobble of the firing rate (cycle-to-cycle irregularity)
            wob = F.interpolate(torch.randn(B, 1, T * 4, device=f0.device), size=n, mode="linear")[:, 0]
            f0s = f0s * (1 + jitter * wob)
        phi = 2 * torch.pi * torch.cumsum(f0s / SR, 1)
        k = torch.arange(1, K + 1, device=f0.device)
        A = up(amps) * (k * f0s[..., None] < SR / 2 - 1000)  # anti-alias
        if jitter > 0:
            A = A * (1 + 0.5 * jitter * 10 * up(torch.randn(B, T, K, device=f0.device) * 0.3))
        th = up(torch.stack([theta.cos(), theta.sin()], -1).flatten(2)).view(B, n, K, 2)
        # sin(k*phi + theta) = sin(k*phi) cos(theta) + cos(k*phi) sin(theta)
        kp = k * phi[..., None]
        harm = (A * (torch.sin(kp) * th[..., 0] + torch.cos(kp) * th[..., 1])).sum(-1)
        noise = self.filtered_noise(noise_mag, n)
        return harm + self.noise_gain * noise

    @staticmethod
    def filtered_noise(mag, n, n_fft=1024, hop=FRAME // 2):
        """White noise shaped per frame by a 64-band magnitude (linear bands to 24 kHz)."""
        B, T, _ = mag.shape
        w = torch.hann_window(n_fft, device=mag.device)
        X = torch.stft(torch.randn(B, n, device=mag.device), n_fft, hop, window=w, return_complex=True)
        m = F.interpolate(mag.transpose(1, 2), size=X.shape[-1], mode="linear", align_corners=False)
        m = F.interpolate(m.transpose(1, 2), size=X.shape[1], mode="linear", align_corners=False).transpose(1, 2)
        return torch.istft(X * m, n_fft, hop, window=w, length=n)


class Crops(torch.utils.data.Dataset):
    def __init__(self, data, labels, splits, crop_s=4.0, n_items=8000):
        self.data, self.labels, self.n = data, labels, n_items
        self.T = int(crop_s * 100)
        self.spans = [(s["name"], s["ride"], s["train"]) for s in splits]
        w = np.array([b - a for _, _, (a, b) in self.spans]); w[[i for i, s in enumerate(self.spans) if s[1] == "aprilia"]] *= 2
        self.p = w / w.sum()

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng()
        name, ride, (a, b) = self.spans[rng.choice(len(self.spans), p=self.p)]
        wind, clean = self.data[name]
        t0 = rng.uniform(a + 1, b - self.T / 100 - 1)
        s = int(t0 * SR); n = self.T * FRAME
        times = t0 + (np.arange(self.T) + 0.5) * 0.01
        f0 = f0_at(self.labels[name], times)
        # tracker-like errors: small slow detune + occasional short glitches
        f0 = f0 * (1 + 0.01 * rng.standard_normal())
        gp = gopro_bands(wind[s : s + n])[: self.T]
        cond = cond_features(f0, gp, BIKES[ride])
        return torch.from_numpy(cond), torch.from_numpy(f0), torch.from_numpy(clean[s : s + n].copy())


def render_val(model, data, labels, splits, out, dev, secs=12):
    """Synth vs target on the middle of each val span: wavs + spectrogram."""
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    fig, ax = plt.subplots(len(splits), 2, figsize=(16, 3 * len(splits)))
    for i, s in enumerate(splits):
        a, b = s["val"]; t0 = (a + b) / 2 - secs / 2
        T = secs * 100; st = int(t0 * SR); n = T * FRAME
        wind, clean = data[s["name"]]
        times = t0 + (np.arange(T) + 0.5) * 0.01
        f0 = f0_at(labels[s["name"]], times)
        cond = cond_features(f0, gopro_bands(wind[st : st + n])[:T], BIKES[s["ride"]])
        with torch.no_grad():
            y = model(torch.from_numpy(cond)[None].to(dev), torch.from_numpy(f0)[None].to(dev), jitter=0.004)[0].cpu().numpy()
        tgt = clean[st : st + n]
        sf.write(out / f"{s['name']}_synth.wav", 0.5 * y / max(np.abs(y).max(), 1e-6), SR, subtype="PCM_24")
        sf.write(out / f"{s['name']}_target.wav", 0.5 * tgt / max(np.abs(tgt).max(), 1e-6), SR, subtype="PCM_24")
        for j, (z, lab) in enumerate([(tgt, "target (jacket mic)"), (y, "synth")]):
            f, t, S = signal.stft(z, SR, nperseg=8192, noverlap=8192 - 960)
            m = f <= 1500
            L = 20 * np.log10(np.abs(S[m]) + 1e-9)
            ax[i, j].pcolormesh(t, f[m], L, vmin=L.max() - 70, vmax=L.max(), shading="auto", cmap="magma")
            ax[i, j].set_title(f"{s['name']}  {lab}")
    plt.tight_layout(); plt.savefig(out / "spectrograms.png", dpi=55); plt.close(fig)
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--aligned", default="data/aligned")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=500)
    args = ap.parse_args()
    run = Path(args.run_dir); run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(args), indent=1))
    dev = "cuda"
    splits = make_splits(args.aligned)
    data = load_pairs(args.aligned, splits)
    labels = {s["name"]: np.load(Path(args.aligned) / f"{s['name']}_f0.npz")["f0"] for s in splits}
    ds = Crops(data, labels, splits, n_items=args.eval_every * args.batch)
    dl = torch.utils.data.DataLoader(ds, args.batch, num_workers=6, persistent_workers=True, drop_last=True)
    model = ExhaustSynth().to(dev)
    print("params %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    log = open(run / "log.csv", "w", newline=""); lw = csv.writer(log)
    lw.writerow(["step", "train_loss", "val_mrstft", "lr", "sec"])
    val_chunks = []
    for s in splits:
        a, b = s["val"]
        for t0 in np.arange(a + 1, b - 5, 4.0):
            val_chunks.append((s, t0))
    step, t0w, acc = 0, time.time(), []
    while step < args.steps:
        for cond, f0, y in dl:
            cond, f0, y = cond.to(dev), f0.to(dev), y.to(dev)
            model.noise_gain = min(1.0, step / 1000)  # harmonics must explain the sound first
            out = model(cond, f0, jitter=0.004)
            loss = mrstft(out, y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); acc.append(loss.item()); step += 1
            if step % args.eval_every == 0 or step == args.steps:
                model.eval(); vl = []
                with torch.no_grad():
                    for s, tv in val_chunks:
                        wind, clean = data[s["name"]]
                        times = tv + (np.arange(400) + 0.5) * 0.01
                        fv = f0_at(labels[s["name"]], times); st = int(tv * SR)
                        c = cond_features(fv, gopro_bands(wind[st : st + 400 * FRAME])[:400], BIKES[s["ride"]])
                        o = model(torch.from_numpy(c)[None].to(dev), torch.from_numpy(fv)[None].to(dev))
                        vl.append(mrstft(o, torch.from_numpy(clean[st : st + 400 * FRAME].copy())[None].to(dev)).item())
                model.train()
                v = float(np.mean(vl))
                lw.writerow([step, np.mean(acc), v, sched.get_last_lr()[0], int(time.time() - t0w)]); log.flush()
                print(f"step {step}  train {np.mean(acc):.4f}  val {v:.4f}  {int(time.time() - t0w)}s", flush=True)
                acc = []
                torch.save({"model": model.state_dict(), "step": step, "val": v}, run / f"synth_{step:05d}.pt")
                render_val(model, data, labels, splits, run / "samples" / f"step_{step:05d}", dev)
            if step >= args.steps:
                break
    print("done", flush=True)


if __name__ == "__main__":
    main()
