"""windclean: wind-ruined GoPro ride audio -> clean exhaust audio rebuilt from real recordings.

usage: windclean INPUT... -o OUT_DIR [--offroad] [--bank NAME] [--mux] [--mix 0..1]
       windclean --build-bank NAME CLEAN_RECORDING...      (make a bank from your own clean recordings)

Per input (any video/audio ffmpeg reads; folders are searched for .mp4/.mov/.m4a/.wav):
  OUT_DIR/<name>_clean.wav   48 kHz 24-bit PCM, Resolve-safe
  OUT_DIR/<name>_clean.mov   with --mux: video stream copied + clean audio (track 1) + original (track 2)
Pipeline: engine RPM tracked from the GoPro audio -> physics smoothing (inertia, sparse shifts) ->
long varispeed runs of real clean exhaust recordings from the chosen bank -> engine on/off gate
(GoPro IMU + audio) so a parked bike is silent apart from the real ambience.
--offroad (v10): trail footage is a different sound world (twitchy throttle by nature, impacts, airborne tyres, low
speed and little wind), and v9's highway rules (smooth rider, steady sources, wind cut hard) make it sound wrong.
So off-road is an explicit mode, not a blend: trail-only bank, RPM follows the GoPro, no smooth-rider prior,
the GoPro's own world loud in the mix with a little real wind kept.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import stitch
from .ambience import OFFROAD_GAIN_DB, ambience, off_bed, wind_layer
from .audio import SR, ensure_ffmpeg, load_any, norm_gain
from .banks import ROOT, bank_names, build_bank, load_bank
from .gate import engine_state, gate_curve, imu_motion_db, roughness
from .physics import evidence, offroad_target, rpm_prior

OFFROAD_HINT = 0.4  # mean roughness above which road mode suggests --offroad (Spiti GX010170 0.89, Kailasagiri trail 0.57)

CKPT = ROOT / "models/tracker.pt"
EXTS = {".mp4", ".mov", ".m4a", ".wav", ".flac", ".mp3"}


def _inputs(paths):
    for p in map(Path, paths):
        if p.is_dir():
            # skip windclean's own outputs, so re-running on a folder doesn't process them again
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in EXTS and not q.stem.endswith("_clean"))
        else:
            yield p


def _gpmf(path, tmp):
    """Extract the GoPro telemetry stream (gpmd) if the file has one."""
    try:
        info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                                         check=True, capture_output=True).stdout)
    except subprocess.CalledProcessError:
        return None
    for s in info.get("streams", []):
        if s.get("codec_tag_string") == "gpmd":
            out = Path(tmp) / "telemetry.gpmf"
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(path), "-map", f"0:{s['index']}",
                            "-codec", "copy", "-f", "rawvideo", str(out)], check=True)
            return out if out.stat().st_size > 0 else None
    return None


def process(path, bank, tracker, out_dir, mux=False, mix=0.0, log=print, offroad=False, amb_db=None):
    t0 = time.time()
    from .tracker import track_file
    x = load_any(path); g = norm_gain(x); gp = x * g; n = len(gp)
    f0, use, _ = track_file(tracker, gp, "cuda" if next(tracker.parameters()).is_cuda else "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        tel = _gpmf(path, tmp)
        motion = imu_motion_db(str(tel), n / SR, len(f0)) if tel else np.full(len(f0), -99.0)
        rough = roughness(str(tel), n / SR, len(f0)) if tel else np.zeros(len(f0))
    on, f0, moving = engine_state(gp, motion, f0)
    # where the GoPro can't hear the engine, assume smooth riding (v9) - except off-road, where the throttle is
    # twitchy by nature: there, follow the tracker as before (v10 will learn the off-road pattern itself)
    conf = evidence(use)
    if offroad:  # follow the GoPro everywhere; the bank is all trail, so no steadiness or terrain preferences
        y, info = stitch.render(bank, offroad_target(f0, bank.f0_max()), n)
    else:
        y, info = stitch.render(bank, rpm_prior(f0, np.maximum(conf, rough), f0_max=bank.f0_max()), n,
                                steady=(1 - conf) * (1 - rough), terrain=rough)
    gate = gate_curve(on, n)
    eq = ROOT / "models/match_eq.npy"
    if eq.exists():  # engine off: the real world at jacket-mic level; on: the GoPro's world under the exhaust, wind ducked
        eq = np.load(eq)
        if offroad:
            y = gate * (y + ambience(gp, eq, OFFROAD_GAIN_DB if amb_db is None else amb_db) + wind_layer(gp, np.sqrt(np.mean(y ** 2)))) \
                + (1 - gate) * off_bed(gp, eq)
        else:
            y = gate * (y + (ambience(gp, eq) if amb_db is None else ambience(gp, eq, amb_db))) + (1 - gate) * off_bed(gp, eq)
    else:
        y = gate * y + (1 - gate) * gp * (np.std(y) / (np.std(gp) + 1e-9))
    if mix > 0:
        y = (1 - mix) * y + mix * gp * (np.std(y) / (np.std(gp) + 1e-9))
    y = y * norm_gain(y)  # -20 dBFS RMS
    peak = np.abs(y).max()
    if peak > 0.97:
        y = y * 0.97 / peak
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / f"{path.stem}_clean.wav"
    sf.write(wav, y.astype(np.float32), SR, subtype="PCM_24")
    log(f"{path.name}: {n / SR:.0f}s, engine on {on.mean():.0%} (IMU {'yes' if tel else 'no'}), off-road {rough.mean():.0%}, "
        f"{info['runs']} runs ({info['cuts_per_s']:.2f} cuts/s), {time.time() - t0:.0f}s -> {wav}")
    if not offroad and rough.mean() > OFFROAD_HINT:
        log(f"  {rough.mean():.0%} of this clip reads as off-road: if it's a trail, re-run with --offroad")
    if mux:
        mov = out_dir / f"{path.stem}_clean.mov"
        # windclean is track 1 and the default (players otherwise pick the GoPro's own default track); stereo AAC
        # plays everywhere (phones, browsers); the lossless audio is the .wav next to it
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(path), "-i", str(wav),
                        "-map", "0:v:0?", "-map", "1:a:0", "-map", "0:a:0", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "320k", "-ac:a:0", "2",
                        "-disposition:a:0", "default", "-disposition:a:1", "0",
                        "-metadata:s:a:0", "title=windclean", "-metadata:s:a:1", "title=original", str(mov)], check=True)
        log(f"  muxed -> {mov}")
    return wav


def main(argv=None):
    ap = argparse.ArgumentParser(prog="windclean", description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", type=Path)
    ap.add_argument("--bank", default=None, help=f"whose exhaust to rebuild with ({', '.join(bank_names())}); "
                    "default scrambler400x, or scrambler400x_offroad with --offroad")
    ap.add_argument("--offroad", action="store_true", help="trail footage: off-road bank, RPM follows the GoPro, "
                    "real ambience up front with some wind kept (don't mix road and trail in one input)")
    ap.add_argument("--build-bank", metavar="NAME", help="label the given clean recordings and save them as bank NAME")
    ap.add_argument("--mux", action="store_true", help="also write a .mov with the video and both audio tracks")
    ap.add_argument("--mix", type=float, default=0.0, help="blend in this much of the original GoPro audio (0..1)")
    ap.add_argument("--ambience", type=float, metavar="DB", help="level of the GoPro's own world (wind cut) under the "
                    "exhaust, dB re the jacket mic: default -12 road, -6 --offroad")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    ensure_ffmpeg()
    if a.build_bank:
        build_bank(a.build_bank, list(_inputs(a.inputs)))
        return
    if a.out is None:
        ap.error("-o/--out is required")
    files = list(_inputs(a.inputs))
    if not files:
        raise SystemExit("no inputs found")
    import torch
    from .tracker import Tracker
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    tracker = Tracker()
    tracker.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    try:
        tracker = tracker.to(dev).eval()
    except RuntimeError as e:  # GPU busy or out of memory: the tracker is small, CPU is fine
        print(f"GPU unavailable ({str(e).splitlines()[0]}), using CPU", flush=True)
        tracker = tracker.to("cpu").eval()
    a.bank = a.bank or ("scrambler400x_offroad" if a.offroad else "scrambler400x")
    bank = load_bank(a.bank)
    print(f"bank {a.bank}: {bank.minutes():.1f} min of rideable exhaust", flush=True)
    failed = 0
    for p in files:
        try:
            process(p, bank, tracker, a.out, a.mux, a.mix, log=lambda s: print(s, flush=True), offroad=a.offroad, amb_db=a.ambience)
        except Exception as e:  # keep going through a folder
            failed += 1
            print(f"{p.name}: FAILED ({e})", file=sys.stderr, flush=True)
    return failed


if __name__ == "__main__":
    main()
