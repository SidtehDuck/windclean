"""Stage A (regression) training.

usage: python -m windclean.train RUN_DIR [--steps 40000] [--batch 8] [--lr 1e-3]
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .audio import SR
from .data import PairCrops, fixed_chunks, load_pairs, make_splits
from .losses import compressed_mag_mse, mrstft
from .model import WindClean


def evaluate(model, chunks, dev):
    model.eval()
    vals = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _, _, w, c in chunks:
            y, _ = model(torch.from_numpy(w)[None].to(dev))
            vals.append(mrstft(y.float(), torch.from_numpy(c)[None].to(dev)).item())
    model.train()
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--aligned", default="data/aligned")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()
    run = Path(args.run_dir); run.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.backends.cudnn.benchmark = True

    splits = make_splits(args.aligned)
    data = load_pairs(args.aligned, splits)
    (run / "splits.json").write_text(json.dumps(splits, indent=1))
    (run / "config.json").write_text(json.dumps(vars(args), indent=1))
    ds = PairCrops(data, splits, n_items=args.eval_every * args.batch, upweight={"aprilia": 2.0})
    dl = torch.utils.data.DataLoader(ds, args.batch, num_workers=8, persistent_workers=True,
                                     pin_memory=True, drop_last=True)
    val = fixed_chunks(data, splits, "val")

    model = WindClean().to(dev)
    opt = torch.optim.AdamW(model.parameters(), args.lr, betas=(0.8, 0.99), weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.03)
    scaler = torch.amp.GradScaler()
    log = open(run / "log.csv", "w", newline=""); lw = csv.writer(log)
    lw.writerow(["step", "train_loss", "val_mrstft", "lr", "sec"])
    best, bad, step, t0, acc = 1e9, 0, 0, time.time(), []
    while step < args.steps:
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out, ymag_c = model(x)
            loss = mrstft(out.float(), y) + 0.5 * compressed_mag_mse(ymag_c.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            acc.append(loss.item()); step += 1
            if step % args.eval_every == 0 or step == args.steps:
                v = evaluate(model, val, dev)
                lw.writerow([step, np.mean(acc), v, sched.get_last_lr()[0], int(time.time() - t0)]); log.flush()
                print(f"step {step}  train {np.mean(acc):.4f}  val {v:.4f}  {int(time.time() - t0)}s", flush=True)
                acc = []
                if v < best:
                    best, bad = v, 0
                    torch.save({"model": model.state_dict(), "step": step, "val": v}, run / "best.pt")
                else:
                    bad += 1
                if bad >= args.patience or step >= args.steps:
                    step = args.steps
                    break
    print(f"done, best val {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
