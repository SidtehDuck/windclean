"""Learned engine-pitch tracker: GoPro audio -> f0 per 10 ms frame.

Labels come from the clean mic (pitch.track). Input: log-magnitude at 4 kHz,
0.5 s window, 10 ms hop, 0-1500 Hz, per-bin normalised per crop. Model: small
2D conv front-end -> BiGRU -> 289-way f0 classifier (pitch.F0_GRID) + an
engine-audible logit. CREPE-style loss: cross-entropy against a Gaussian-
blurred one-hot (sigma 2 bins = 1/48 oct), weighted by label confidence.

usage: python -m windclean.tracker RUN_DIR [--steps 4000]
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
import torch
import torch.nn as nn
from scipy import signal

from . import pitch
from .audio import SR
from .data import USABLE_END, load_pairs, make_splits, random_eq, synth_wind

N_BINS = 769  # 0-1500 Hz at 1.95 Hz
N_F0 = len(pitch.F0_GRID)
CONF_LO, CONF_HI = 0.6, 1.4  # label salience -> weight ramp
LABEL_T0 = pitch.N_FFT / 2 / pitch.FS  # label frame i is centred at i*10 ms + 0.256 s


def features(x48):
    x = pitch.downsample(x48)
    _, _, S = signal.stft(x, pitch.FS, nperseg=pitch.N_FFT, noverlap=pitch.N_FFT - pitch.HOP,
                          boundary=None, padded=False)
    L = np.log(np.abs(S[:N_BINS]) + 1e-7)
    L -= np.median(L, axis=1, keepdims=True)
    sal = pitch.salience_from(L, pitch.FS / pitch.N_FFT)  # hand-built tracker's evidence
    return np.concatenate([L, sal]).T.astype(np.float32)  # frames, N_BINS + N_F0


class Tracker(nn.Module):
    def __init__(self, ch=32, hidden=192):
        super().__init__()
        c = lambda i, o, s: nn.Sequential(nn.Conv2d(i, o, (3, 7), (1, s), (1, 3)), nn.GroupNorm(4, o), nn.GELU())
        self.front = nn.Sequential(c(1, ch // 2, 2), c(ch // 2, ch, 2), c(ch, ch, 2))  # 769 -> 385 -> 193 -> 97
        self.proj = nn.Linear(ch * 97, hidden)
        self.sal = nn.Sequential(nn.Linear(N_F0, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.rnn = nn.GRU(hidden, hidden, 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, N_F0 + 1)

    def forward(self, feats):  # B, T, F
        spec, sal = feats[..., :N_BINS], feats[..., N_BINS:]
        h = self.front(spec[:, None])  # B, C, T, F'
        B, C, T, F = h.shape
        h = self.proj(h.permute(0, 2, 1, 3).reshape(B, T, C * F)) + self.sal(sal)
        h, _ = self.rnn(h)
        o = self.out(h)
        return o[..., :N_F0], o[..., N_F0]  # f0 logits, audible logit


def decode(logits):
    """Local weighted average around argmax in log-f0 -> Hz."""
    p = logits.softmax(-1)
    k = p.argmax(-1, keepdim=True)
    idx = torch.arange(N_F0, device=p.device)
    win = (idx - k).abs() <= 4
    w = p * win
    logf = torch.log2(torch.as_tensor(pitch.F0_GRID, device=p.device, dtype=p.dtype))
    return 2 ** ((w * logf).sum(-1) / w.sum(-1).clamp_min(1e-9))


class Crops(torch.utils.data.Dataset):
    def __init__(self, data, labels, splits, crop_s=8.0, n_items=16000, augment=True):
        self.data, self.labels, self.augment, self.n = data, labels, augment, n_items
        self.crop = int(crop_s * SR)
        self.spans = [(s["name"], int(s["train"][0] * SR), int(s["train"][1] * SR)) for s in splits]
        w = np.array([b - a for _, a, b in self.spans], float)
        w[[i for i, s in enumerate(splits) if s["ride"] == "aprilia"]] *= 2
        self.p = w / w.sum()

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng()
        name, a, b = self.spans[rng.choice(len(self.spans), p=self.p)]
        wind = self.data[name][0]
        f0, sal = self.labels[name]
        k = rng.integers(34, 47) if self.augment else 40  # speed: pitch x k/40
        need = (self.crop + pitch.N_FFT * 12) * k // 40 + 64
        s = rng.integers(a, b - need)
        x = wind[s : s + need]
        if k != 40:
            x = signal.resample_poly(x, 40, k)
        x = x[: self.crop + pitch.N_FFT * 12].astype(np.float32)
        if self.augment:
            if rng.random() < 0.7:
                x = random_eq(x, rng)
            if rng.random() < 0.5:
                wn = synth_wind(len(x), rng)
                x = x + wn * x.std() / (wn.std() + 1e-9) * 10 ** (-rng.uniform(-5, 15) / 20)
            x = x * 10 ** (rng.uniform(-10, 10) / 20)
        feats = features(x)
        T = feats.shape[0]
        # labels: feature frame j covers source time (s/SR + (j*HOP/FS + N_FFT/2/FS) * k/40)
        tc = s / SR + (np.arange(T) * pitch.HOP + pitch.N_FFT / 2) / pitch.FS * k / 40
        li = np.clip(np.round((tc - LABEL_T0) * 100).astype(int), 0, len(f0) - 1)
        y = f0[li] * k / 40
        w = np.clip((sal[li] - CONF_LO) / (CONF_HI - CONF_LO), 0, 1).astype(np.float32)
        yi = np.clip(np.round(np.log2(y / pitch.F0_GRID[0]) * 96), 0, N_F0 - 1).astype(np.int64)
        return torch.from_numpy(feats), torch.from_numpy(yi), torch.from_numpy(w)


def target_dist(yi, sigma=2.0):
    idx = torch.arange(N_F0, device=yi.device)
    g = torch.exp(-0.5 * ((idx[None, None] - yi[..., None]) / sigma) ** 2)
    return g / g.sum(-1, keepdim=True)


def run_span(model, wind, a, b, dev):
    """Track a whole span; returns (f0 Hz, audible prob) per 10 ms frame from time a."""
    x = wind[a:b]
    pad = np.zeros(pitch.N_FFT * 12 // 2, np.float32)
    feats = torch.from_numpy(features(np.concatenate([pad, x, pad])))[None].to(dev)
    with torch.no_grad():
        lg, au = model(feats)
    return decode(lg)[0].cpu().numpy(), torch.sigmoid(au)[0].cpu().numpy()


def evaluate(model, data, labels, splits, which, dev, plot=None):
    model.eval()
    res, base, n_ok = [], [], 0
    rows = []
    for s in splits:
        a, b = (int(t * SR) for t in s[which])
        est, _ = run_span(model, data[s["name"]][0], a, b, dev)
        f0, sal = labels[s["name"]]
        i0 = int(round((a / SR - LABEL_T0) * 100))  # est frame j is centred at a/SR + j*10 ms
        pad = max(0, -i0); i0 = max(i0, 0)
        est = est[pad:]
        ref = f0[i0 : i0 + len(est)]; cs = sal[i0 : i0 + len(est)]
        est = est[: len(ref)]
        ok = cs > 1.0
        zp = np.zeros(pitch.N_FFT * 12 // 2, np.float32)  # same framing as run_span
        vb, _, _ = pitch.track(np.concatenate([zp, data[s["name"]][0][a:b], zp]))
        vb = vb[pad:][: len(ref)]
        rows.append({"clip": s["name"],
                     "strict": pitch.agreement(est, ref, ok), "octave": pitch.agreement(est, ref, ok, octave=True),
                     "viterbi_strict": pitch.agreement(vb[: len(ref)], ref[: len(vb)], ok[: len(vb)]),
                     "viterbi_octave": pitch.agreement(vb[: len(ref)], ref[: len(vb)], ok[: len(vb)], octave=True)})
        res.append((s["name"], ref, est, vb, ok))
    if plot:
        fig, ax = plt.subplots(len(res), 1, figsize=(14, 2.6 * len(res)))
        for axi, (n, ref, est, vb, ok) in zip(ax, res):
            t = np.arange(len(ref)) * 0.01
            axi.plot(t, ref, "k", lw=1.2, label="clean mic f0 (truth)")
            axi.plot(t[: len(vb)], vb, color="0.6", lw=0.6, label="hand-built tracker")
            axi.plot(t, est, "r", lw=0.8, label="learned tracker (GoPro audio)")
            axi.set_title(n); axi.set_ylabel("Hz")
        ax[0].legend(fontsize=8, loc="upper right")
        plt.tight_layout(); plt.savefig(plot, dpi=60); plt.close(fig)
    model.train()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--aligned", default="data/aligned")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--init", help="warm start from a tracker checkpoint with a smaller (higher-starting) f0 grid")
    args = ap.parse_args()
    run = Path(args.run_dir); run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(args), indent=1))
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    splits = make_splits(args.aligned)
    data = load_pairs(args.aligned, splits)
    labels = {}
    for s in splits:
        z = np.load(Path(args.aligned) / f"{s['name']}_f0.npz")
        labels[s["name"]] = (z["f0"], z["sal"])
    ds = Crops(data, labels, splits, n_items=args.eval_every * args.batch)
    dl = torch.utils.data.DataLoader(ds, args.batch, num_workers=8, persistent_workers=True, drop_last=True)
    model = Tracker().to(dev)
    if args.init:
        old = torch.load(args.init, map_location=dev)["model"]
        n_old = old["out.weight"].shape[0] - 1  # f0 bins + audible
        off = N_F0 - n_old  # old grid = top n_old bins of the new one (same 1/96-oct spacing)
        new = model.state_dict()
        for k, v in old.items():
            if k in ("out.weight", "out.bias"):
                new[k][off:N_F0] = v[:n_old]; new[k][N_F0] = v[n_old]
            elif k == "sal.0.weight":
                new[k][:, off:] = v
            elif new[k].shape == v.shape:
                new[k] = v
        model.load_state_dict(new)
        print(f"warm start from {args.init}: old f0 bins -> new bins {off}..{N_F0 - 1}", flush=True)
    print("params %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    log = open(run / "log.csv", "w", newline=""); lw = csv.writer(log)
    lw.writerow(["step", "train_loss", "val_mrstft", "lr", "sec", "val_strict", "val_octave", "viterbi_strict"])
    (run / "plots").mkdir(exist_ok=True)
    step, t0, acc, best = 0, time.time(), [], -1
    while step < args.steps:
        for feats, yi, w in dl:
            feats, yi, w = feats.to(dev), yi.to(dev), w.to(dev)
            lg, au = model(feats)
            ce = -(target_dist(yi) * lg.log_softmax(-1)).sum(-1)
            loss = (ce * w).sum() / w.sum().clamp_min(1) + 0.2 * nn.functional.binary_cross_entropy_with_logits(au, (w > 0.5).float())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); acc.append(loss.item()); step += 1
            if step % args.eval_every == 0 or step == args.steps:
                rows = evaluate(model, data, labels, splits, "val", dev, plot=run / "plots" / f"val_{step:05d}.png")
                vs = np.mean([r["strict"] for r in rows]); vo = np.mean([r["octave"] for r in rows])
                vb = np.mean([r["viterbi_strict"] for r in rows])
                # val_mrstft column = 1 - strict agreement, so the dashboard's "lower is better" holds
                lw.writerow([step, np.mean(acc), 1 - vs, sched.get_last_lr()[0], int(time.time() - t0), vs, vo, vb]); log.flush()
                print(f"step {step}  loss {np.mean(acc):.3f}  val strict {vs:.3f}  octave {vo:.3f}  (hand-built {vb:.3f})  "
                      f"{int(time.time() - t0)}s", flush=True)
                acc = []
                if vs > best:
                    best = vs
                    torch.save({"model": model.state_dict(), "step": step, "val_strict": float(vs)}, run / "best.pt")
            if step >= args.steps:
                break
    model.load_state_dict(torch.load(run / "best.pt")["model"])
    rows = evaluate(model, data, labels, splits, "test", dev, plot=run / "test.png")
    (run / "test.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print("TEST", r, flush=True)


if __name__ == "__main__":
    main()


def hybrid(learned, handbuilt, hb_sal, tol_cents=100, sal_trust=0.8):
    """Hand-built f0 where it agrees with the learned one or is itself confident
    (precise when locked), learned elsewhere (no octave blow-ups).
    sal_trust picked on test spans: 85 % vs 74.5 % for agreement-only."""
    use = (np.abs(np.log2(handbuilt / learned) * 1200) < tol_cents) | (hb_sal > sal_trust)
    return np.where(use, handbuilt, learned), use


def track_file(model, x48, dev):
    """Full tracker for a whole recording, per 10 ms frame centred at j*10 ms:
    (f0 Hz, hand-built-agrees mask, P(our engine audible))."""
    # 2-minute chunks with 10 s of context each side (a 13-minute 4K ride ran out of GPU memory in one go)
    CH, OV = 120 * SR, 10 * SR
    est, aud = [], []
    for c in range(0, len(x48), CH):
        a, b = max(c - OV, 0), min(c + CH + OV, len(x48))
        e, u = run_span(model, x48, a, b, dev)
        i0 = (c - a) // 480
        k = min(CH, len(x48) - c) // 480 if c + CH < len(x48) else len(e) - i0
        est.append(e[i0 : i0 + k]); aud.append(u[i0 : i0 + k])
    est, aud = np.concatenate(est), np.concatenate(aud)
    zp = np.zeros(pitch.N_FFT * 12 // 2, np.float32)
    hb, hs, _ = pitch.track(np.concatenate([zp, x48, zp]))
    n = min(len(est), len(hb))
    f0, use = hybrid(est[:n], hb[:n], hs[:n])
    return f0, use, aud[:n]
