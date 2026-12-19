"""Stage B: adversarial fine-tune of a stage A checkpoint.

usage: python -m windclean.train_gan RUN_DIR --init STAGE_A/best.pt [--steps 8000]

Generator = WindClean initialised from stage A. Discriminator = multi-resolution
spectrogram discriminator (magnitudes only, 3 resolutions), LSGAN + feature
matching. The stage A reconstruction loss stays in (x10) so the output can't
drift from the clean mic; the adversarial part only sharpens what regression
would blur (exhaust buried under wind). Val mrstft is logged but is NOT the
selection criterion here: every 1000 steps a checkpoint plus listening samples
from fixed val chunks go to RUN_DIR/samples/step_XXXXX/, pick by ear.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import SR
from .data import PairCrops, fixed_chunks, load_pairs, make_splits
from .losses import compressed_mag_mse, mrstft
from .model import WindClean
from .train import evaluate


class SpecD(nn.Module):
    """One resolution of a UnivNet-style spectrogram discriminator."""

    def __init__(self, n_fft, ch=32):
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        wn = nn.utils.parametrizations.weight_norm
        self.convs = nn.ModuleList([
            wn(nn.Conv2d(1, ch, (3, 9), padding=(1, 4))),
            wn(nn.Conv2d(ch, ch, (3, 9), (1, 2), padding=(1, 4))),
            wn(nn.Conv2d(ch, ch, (3, 9), (1, 2), padding=(1, 4))),
            wn(nn.Conv2d(ch, ch, (3, 9), (1, 2), padding=(1, 4))),
            wn(nn.Conv2d(ch, ch, (3, 3), padding=(1, 1))),
        ])
        self.out = wn(nn.Conv2d(ch, 1, (3, 3), padding=(1, 1)))

    def forward(self, wav):
        S = torch.stft(wav.float(), self.n_fft, self.n_fft // 4, window=self.window, return_complex=True)
        h = (S.abs() + 1e-5).log().transpose(1, 2)[:, None]  # B,1,T,F
        fmap = []
        for c in self.convs:
            h = F.leaky_relu(c(h), 0.1)
            fmap.append(h)
        return self.out(h), fmap


class MultiResD(nn.Module):
    def __init__(self, resolutions=(512, 1024, 2048)):
        super().__init__()
        self.ds = nn.ModuleList([SpecD(n) for n in resolutions])

    def forward(self, wav):
        return [d(wav) for d in self.ds]


def d_loss(real, fake):
    return sum(torch.mean((1 - r) ** 2) + torch.mean(f ** 2) for (r, _), (f, _) in zip(real, fake))


def g_loss(real, fake):
    adv = sum(torch.mean((1 - f) ** 2) for f, _ in fake)
    fm = sum(F.l1_loss(fh, rh.detach()) for (_, rm), (_, fmp) in zip(real, fake) for rh, fh in zip(rm, fmp))
    return adv, fm


def write_samples(G, chunks, out, dev):
    out.mkdir(parents=True, exist_ok=True)
    G.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for name, t, w, _ in chunks:
            y, _ = G(torch.from_numpy(w)[None].to(dev))
            y = y[0].float().cpu().numpy()
            sf.write(out / f"{name}_t{int(t):04d}.wav", 0.5 * y / max(np.abs(y).max(), 1e-6), SR, subtype="PCM_24")
    G.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--init", required=True)
    ap.add_argument("--aligned", default="data/aligned")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr_g", type=float, default=1e-4)
    ap.add_argument("--lr_d", type=float, default=2e-4)
    ap.add_argument("--rec_w", type=float, default=10.0)
    ap.add_argument("--fm_w", type=float, default=2.0)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--save_every", type=int, default=1000)
    args = ap.parse_args()
    run = Path(args.run_dir); run.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.backends.cudnn.benchmark = True

    splits = make_splits(args.aligned)
    data = load_pairs(args.aligned, splits)
    (run / "config.json").write_text(json.dumps(vars(args), indent=1))
    ds = PairCrops(data, splits, n_items=args.eval_every * args.batch, upweight={"aprilia": 2.0})
    dl = torch.utils.data.DataLoader(ds, args.batch, num_workers=8, persistent_workers=True,
                                     pin_memory=True, drop_last=True)
    val = fixed_chunks(data, splits, "val")
    # 4 listening chunks: one per clip, from the middle of its val span
    by_clip = {}
    for c in val:
        by_clip.setdefault(c[0], []).append(c)
    listen = [v[len(v) // 2] for v in by_clip.values()]

    G = WindClean().to(dev)
    G.load_state_dict(torch.load(args.init, map_location=dev)["model"])
    D = MultiResD().to(dev)
    opt_g = torch.optim.AdamW(G.parameters(), args.lr_g, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(D.parameters(), args.lr_d, betas=(0.8, 0.99))
    sc_g, sc_d = torch.amp.GradScaler(), torch.amp.GradScaler()
    write_samples(G, listen, run / "samples" / "step_00000", dev)  # = stage A, for reference

    log = open(run / "log.csv", "w", newline=""); lw = csv.writer(log)
    lw.writerow(["step", "train_loss", "val_mrstft", "lr", "sec", "d_loss", "adv", "fm"])
    step, t0, acc = 0, time.time(), {"rec": [], "d": [], "adv": [], "fm": []}
    while step < args.steps:
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out, ymag_c = G(x)
            out = out.float()
            # discriminator
            with torch.autocast("cuda", dtype=torch.float16):
                ld = d_loss(D(y), D(out.detach()))
            opt_d.zero_grad(set_to_none=True)
            sc_d.scale(ld).backward(); sc_d.step(opt_d); sc_d.update()
            # generator
            rec = mrstft(out, y) + 0.5 * compressed_mag_mse(ymag_c.float(), y)
            with torch.autocast("cuda", dtype=torch.float16):
                adv, fm = g_loss(D(y), D(out))
            lg = args.rec_w * rec + adv + args.fm_w * fm
            opt_g.zero_grad(set_to_none=True)
            sc_g.scale(lg).backward()
            sc_g.unscale_(opt_g); torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0)
            sc_g.step(opt_g); sc_g.update()
            for k, v in (("rec", rec), ("d", ld), ("adv", adv), ("fm", fm)):
                acc[k].append(v.item())
            step += 1
            if step % args.eval_every == 0 or step == args.steps:
                v = evaluate(G, val, dev)
                m = {k: float(np.mean(a)) for k, a in acc.items()}
                lw.writerow([step, m["rec"], v, args.lr_g, int(time.time() - t0), m["d"], m["adv"], m["fm"]]); log.flush()
                print(f"step {step}  rec {m['rec']:.4f}  val {v:.4f}  D {m['d']:.3f}  adv {m['adv']:.3f}  "
                      f"fm {m['fm']:.3f}  {int(time.time() - t0)}s", flush=True)
                acc = {k: [] for k in acc}
            if step % args.save_every == 0 or step == args.steps:
                torch.save({"model": G.state_dict(), "step": step}, run / f"G_{step:05d}.pt")
                write_samples(G, listen, run / "samples" / f"step_{step:05d}", dev)
            if step >= args.steps:
                break
    print("done", flush=True)


if __name__ == "__main__":
    main()
